"""CPU-only gradient isolation, update, checkpoint and inference checks.

Uses small synthetic inputs with real enhancement/detection networks and losses.
Does not measure accuracy or launch an experiment. All outputs use a temp folder.
"""
import copy
import os
import sys
import tempfile
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ.setdefault("OMP_NUM_THREADS", "1")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import torch

from D_FINE_N_UIE_Ours_6_no_join_1.train import build_config, build_parser
from D_FINE_N_UIE_Ours_6_no_join_1.solver import N5IndependentSolver
from D_FINE_N_UIE_Ours_6_no_join_1.independent_engine import train_one_epoch_independent


def snapshot(module):
    return {key: value.detach().clone() for key, value in module.state_dict().items()}


def equal_snapshot(module, state):
    return all(torch.equal(value, state[key]) for key, value in module.state_dict().items())


def main():
    torch.set_num_threads(1)
    torch.manual_seed(7)
    device = torch.device("cpu")
    config = str(Path(__file__).with_name("dfine_hgnetv2_n_duo.yml"))
    with tempfile.TemporaryDirectory(prefix="ours6_nojoin_check_") as scratch:
        common = ["-c", config, "--device", "cpu", "--use-amp", "--preview-count", "0",
                  "--uie-num-workers", "0", "-u", "eval_spatial_size=[128,128]",
                  "train_dataloader.num_workers=0", "val_dataloader.num_workers=0"]

        def make_solver(mode, checkpoint=None):
            options = ["--output-dir", f"{scratch}/{mode}",
                       "--summary-dir", f"{scratch}/{mode}_tb"]
            if checkpoint:
                options += ["-r", str(checkpoint)]
            args = build_parser().parse_args(options + common)
            cfg = build_config(args)
            solver = N5IndependentSolver(cfg, args)
            return solver

        solver = make_solver("initial")
        solver.train()
        model = solver.model.train()
        enhancer_ids = {id(p) for g in solver.uie_optimizer.param_groups for p in g["params"]}
        detector_ids = {id(p) for g in solver.optimizer.param_groups for p in g["params"]}
        assert not enhancer_ids & detector_ids
        assert enhancer_ids | detector_ids == {id(p) for p in model.parameters() if p.requires_grad}
        assert sum(p.numel() for p in model.parameters()) == 3_004_420

        samples = torch.rand(2, 3, 128, 128)
        labels = torch.ones(2, 128, 128, dtype=torch.long)
        targets = [dict(labels=torch.tensor([i]), boxes=torch.tensor([[.5, .5, .25, .25]]),
                        sam_labels=labels[i]) for i in range(2)]
        paired = torch.rand(1, 3, 64, 64)
        paired_truth = (paired * .8 + .05).clamp(0, 1)
        paired_labels = torch.ones(1, 64, 64, dtype=torch.long)
        before_enhancer = snapshot(model.enhancer)
        solver.optimizer.zero_grad(set_to_none=True)
        solver.uie_optimizer.zero_grad(set_to_none=True)
        outputs = model(samples, targets=targets)
        det_loss = sum(solver.criterion(outputs, targets, epoch=0).values())
        det_loss.backward()
        assert all(p.grad is None for p in model.enhancer.parameters())
        assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in model.detector.parameters())
        solver.optimizer.step()
        assert equal_snapshot(model.enhancer, before_enhancer)
        solver.optimizer.zero_grad(set_to_none=True)
        before_detector = snapshot(model.detector)
        enhanced = model.enhance(paired, paired_labels)
        uie_loss = solver.uie_criterion(enhanced, paired_truth, paired_labels)[0]
        uie_loss.backward()
        assert all(p.grad is None for p in model.detector.parameters())
        assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in model.enhancer.parameters())
        solver.uie_optimizer.step()
        assert equal_snapshot(model.detector, before_detector)
        assert not equal_snapshot(model.enhancer, before_enhancer)
        solver.uie_optimizer.zero_grad(set_to_none=True)
        print("PASS: detection cannot update enhancer; LSUI cannot update detector", flush=True)

        batch = [(samples, targets)] * 4
        lsui = [(paired, paired_truth, paired_labels, ["synthetic"])]
        for use_scaler in [False, True]:
            before_det = snapshot(model.detector)
            before_uie = snapshot(model.enhancer)
            det_warmup = solver.lr_warmup_scheduler.last_step
            uie_warmup = solver.uie_lr_warmup_scheduler.last_step
            ema_updates = solver.ema.updates
            detector_ema_updates = solver.ema.detector_updates
            stats = train_one_epoch_independent(
                model, solver.criterion, batch, lsui, solver.uie_criterion,
                solver.optimizer, device, 0, uie_optimizer=solver.uie_optimizer,
                max_norm=.1, epochs=100, print_freq=100,
                scaler=solver.scaler if use_scaler else None,
                uie_scaler=solver.uie_scaler if use_scaler else None,
                ema=solver.ema, lr_warmup_scheduler=solver.lr_warmup_scheduler,
                uie_lr_warmup_scheduler=solver.uie_lr_warmup_scheduler,
            )
            assert "loss_joint" not in stats and "loss" not in stats
            assert "loss_detection" in stats and "loss_uie" in stats
            assert not equal_snapshot(model.detector, before_det)
            assert not equal_snapshot(model.enhancer, before_uie)
            assert solver.lr_warmup_scheduler.last_step == det_warmup + 1
            assert solver.uie_lr_warmup_scheduler.last_step == uie_warmup + 4
            assert solver.ema.updates == ema_updates + 4
            assert solver.ema.detector_updates == detector_ema_updates + 1
            assert stats["detector_updates"] == 1 and stats["enhancement_updates"] == 4
        print("PASS: detector updates once per four micro-batches; enhancement updates every batch", flush=True)

        solver.last_epoch = 3
        checkpoint = Path(scratch) / "no_join.pth"
        state = solver.state_dict()
        for key in ["optimizer", "uie_optimizer", "lr_scheduler", "uie_lr_scheduler",
                    "lr_warmup_scheduler", "uie_lr_warmup_scheduler", "scaler", "uie_scaler"]:
            assert key in state, key
        torch.save(state, checkpoint)
        resumed = make_solver("resume", checkpoint)
        resumed.train()
        assert resumed.last_epoch == 3
        assert resumed.ema.detector_updates == solver.ema.detector_updates
        assert resumed.ema.updates == solver.ema.updates
        assert equal_snapshot(resumed.model, snapshot(model))
        assert len(resumed.optimizer.state) == len(solver.optimizer.state) > 0
        assert len(resumed.uie_optimizer.state) == len(solver.uie_optimizer.state) > 0
        assert resumed.lr_warmup_scheduler.last_step == solver.lr_warmup_scheduler.last_step
        assert resumed.uie_lr_warmup_scheduler.last_step == solver.uie_lr_warmup_scheduler.last_step
        invalid = dict(state, architecture="OURS6_SAM_REGION_UIE_N5_PHYSICAL_BATCH")
        try:
            resumed.load_state_dict(invalid)
        except ValueError:
            pass
        else:
            raise AssertionError("Original joint checkpoint must be rejected")
        print("PASS: both optimizers/schedules/scalers restore; joint checkpoint rejected", flush=True)

        evaluation = make_solver("evaluation", checkpoint)
        evaluation.eval()
        pipeline = evaluation.ema.module.eval()
        with torch.no_grad():
            actual = pipeline(samples, targets=targets)
            expected = pipeline.detector(pipeline.enhance(samples, labels).clamp(0, 1), targets=targets)
        for key in ["pred_logits", "pred_boxes"]:
            assert torch.allclose(actual[key], expected[key], atol=1e-6)
        print("PASS: test setup restores checkpoint; serial enhancement/detection inference matches", flush=True)
        for instance in [solver, resumed, evaluation]:
            if instance.writer:
                instance.writer.close()
    print("ALL_NO_JOIN_1_CPU_CHECKS_PASSED", flush=True)


if __name__ == "__main__":
    main()
