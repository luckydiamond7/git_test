"""CPU numerical check of detector accumulation and unchanged enhancement updates."""
import copy
import os
import sys
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = ""
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import torch
from torch import nn
from src.optim import ModelEMA
from D_FINE_N_UIE_Ours_6_no_join_1.independent_engine import train_one_epoch_independent
from D_FINE_N_UIE_Ours_6_no_join_1.task_ema import TaskEMA


class Pipeline(nn.Module):
    def __init__(self):
        super().__init__()
        self.enhancer = nn.Conv2d(1, 1, 1, bias=False)
        self.detector = nn.Conv2d(1, 1, 1, bias=False)
        nn.init.constant_(self.enhancer.weight, .4)
        nn.init.constant_(self.detector.weight, .7)

    def enhance(self, inputs, labels):
        return self.enhancer(inputs)

    def forward(self, samples, targets, uie_inputs, uie_labels, independent_train):
        return {"prediction": self.detector(self.enhancer(samples).detach())}, self.enhancer(uie_inputs)


class DetectionLoss(nn.Module):
    def __init__(self):
        super().__init__()
        self.metas = []

    def forward(self, outputs, targets, **kwargs):
        self.metas.append(kwargs)
        return {"loss_det": (outputs["prediction"] - targets[0]["value"]).square().mean()}


class EnhancementLoss(nn.Module):
    def set_epoch(self, epoch):
        pass

    def forward(self, prediction, target, labels):
        loss = (prediction - target).square().mean()
        return loss, loss, loss * 0, loss * 0, loss * 0, loss * 0


class Optimizer(torch.optim.SGD):
    def __init__(self, parameters, lr):
        super().__init__(parameters, lr=lr)
        self.steps = 0

    def step(self, closure=None):
        self.steps += 1
        return super().step(closure)


class Clock:
    def __init__(self):
        self.steps = 0

    def step(self):
        self.steps += 1


class Scaler:
    def __init__(self, factor):
        self.factor = factor
        self.unscaled = False
        self.updates = 0

    def scale(self, value):
        return value * self.factor

    def unscale_(self, optimizer):
        assert not self.unscaled
        for group in optimizer.param_groups:
            for parameter in group["params"]:
                if parameter.grad is not None:
                    parameter.grad.div_(self.factor)
        self.unscaled = True

    def step(self, optimizer):
        if not self.unscaled:
            self.unscale_(optimizer)
        optimizer.step()

    def update(self):
        self.unscaled = False
        self.updates += 1
        self.factor *= 2


def compare(count, enabled, limit=0):
    model = Pipeline()
    reference = copy.deepcopy(model)
    det = Optimizer(model.detector.parameters(), .025)
    uie = Optimizer(model.enhancer.parameters(), .015)
    ref_det = Optimizer(reference.detector.parameters(), .025)
    ref_uie = Optimizer(reference.enhancer.parameters(), .015)
    ema = TaskEMA(ModelEMA(model, decay=.7, warmups=5))
    ref_enh_ema = ModelEMA(reference, decay=.7, warmups=5)
    ref_det_ema = ModelEMA(reference, decay=.7, warmups=5)
    det_clock, uie_clock = Clock(), Clock()
    det_scaler, uie_scaler = (Scaler(8), Scaler(16)) if enabled else (None, None)
    inputs = [torch.full((1, 1, 1, 1), 1 + i / 10) for i in range(count)]
    batches = [(value, [dict(value=torch.tensor(.2))]) for value in inputs]
    labels = torch.ones((1, 1, 1), dtype=torch.long)
    pairs = [(torch.full((1, 1, 1, 1), x), torch.full((1, 1, 1, 1), .25), labels, ["toy"])
             for x in [.8, 1.2]]
    criterion = DetectionLoss()
    stats = train_one_epoch_independent(
        model, criterion, batches, pairs, EnhancementLoss(), det, torch.device("cpu"), 2,
        uie_optimizer=uie, gradient_accumulation_steps=4, max_norm=.2,
        scaler=det_scaler, uie_scaler=uie_scaler, ema=ema,
        lr_warmup_scheduler=det_clock, uie_lr_warmup_scheduler=uie_clock,
        max_train_steps=limit, epochs=100, print_freq=1000,
    )
    processed = min(count, limit) if limit else count
    usable = processed // 4 * 4
    ref_det.zero_grad(set_to_none=True)
    for index in range(processed):
        if index < usable:
            prediction = reference.detector(reference.enhancer(inputs[index]).detach())
            ((prediction - .2).square().mean() / 4).backward()
            if (index + 1) % 4 == 0:
                torch.nn.utils.clip_grad_norm_(reference.detector.parameters(), .2)
                ref_det.step()
                ref_det.zero_grad(set_to_none=True)
        paired, truth, _, _ = pairs[index % len(pairs)]
        ref_uie.zero_grad(set_to_none=True)
        (reference.enhancer(paired) - truth).square().mean().backward()
        torch.nn.utils.clip_grad_norm_(reference.enhancer.parameters(), .2)
        ref_uie.step()
        ref_uie.zero_grad(set_to_none=True)
        ref_enh_ema.update(reference)
        if index < usable and (index + 1) % 4 == 0:
            ref_det_ema.update(reference)
    for actual, expected in [(model.detector, reference.detector),
                             (model.enhancer, reference.enhancer),
                             (ema.module.detector, ref_det_ema.module.detector),
                             (ema.module.enhancer, ref_enh_ema.module.enhancer)]:
        for a, b in zip(actual.parameters(), expected.parameters()):
            assert torch.allclose(a, b, atol=1e-7, rtol=1e-6)
    assert det.steps == det_clock.steps == ema.detector_updates == processed // 4
    assert uie.steps == uie_clock.steps == ema.updates == processed
    assert stats["detector_updates"] == processed // 4
    assert stats["enhancement_updates"] == processed
    assert len(criterion.metas) == usable
    for index, meta in enumerate(criterion.metas):
        assert meta == dict(epoch=2, step=index // 4,
                            global_step=2 * (processed // 4) + index // 4,
                            epoch_step=processed // 4)
    assert all(p.grad is None for p in model.parameters())
    assert "loss_joint" not in stats
    if enabled:
        assert det_scaler.updates == processed // 4 and uie_scaler.updates == processed
    print(f"PASS n={count}, limit={limit}, scaled={enabled}: detector={det.steps}, enhancement={uie.steps}", flush=True)


if __name__ == "__main__":
    torch.set_num_threads(1)
    for scaled in [False, True]:
        for size in [1, 3, 4, 5, 8, 9]:
            compare(size, scaled)
        compare(9, scaled, limit=5)
    print("ALL_DETECTOR_ACCUMULATION_NUMERICAL_CHECKS_PASSED", flush=True)
