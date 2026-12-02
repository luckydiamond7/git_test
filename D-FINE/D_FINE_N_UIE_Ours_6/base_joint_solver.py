"""Local base solver for pretrained SAM UIE + D-FINE joint training."""

import datetime
import itertools
import json
import time
from pathlib import Path

import torch

from src.misc import dist_utils
from src.solver._solver import BaseSolver
from D_FINE_N_UIE_Ours_6.det_engine import evaluate

from D_FINE_N_UIE_Ours_6.components import build_paired_loader, build_uie_loss
from D_FINE_N_UIE_Ours_6.joint_engine import train_one_epoch_joint


class LiteUIEJointSolver(BaseSolver):
    def __init__(self, cfg, joint_args):
        super().__init__(cfg)
        self.joint_args = joint_args
        self.best_detection_metrics = {"stg1": float("-inf"), "stg2": float("-inf")}

    @staticmethod
    def _truncate_ffn_state(current_state, pretrained_state):
        adapted = 0
        for key, current_value in current_state.items():
            if key not in pretrained_state:
                continue
            pretrained_value = pretrained_state[key]
            if current_value.shape == pretrained_value.shape:
                continue
            if "linear1" not in key and "linear2" not in key:
                continue
            if current_value.ndim != pretrained_value.ndim:
                continue
            if not all(
                old >= new
                for new, old in zip(current_value.shape, pretrained_value.shape)
            ):
                continue
            candidate = pretrained_value[
                tuple(slice(0, size) for size in current_value.shape)
            ].contiguous()
            if candidate.shape == current_value.shape:
                pretrained_state[key] = candidate
                adapted += 1
        return adapted

    def load_tuning_state(self, path):
        state = (
            torch.hub.load_state_dict_from_url(path, map_location="cpu")
            if path.startswith("http")
            else torch.load(path, map_location="cpu")
        )
        detector = dist_utils.de_parallel(self.model).detector
        pretrained = state["ema"]["module"] if "ema" in state else state["model"]
        try:
            pretrained = self._adjust_head_parameters(detector.state_dict(), pretrained)
        except Exception:
            pass
        adapted = self._truncate_ffn_state(detector.state_dict(), pretrained)
        matched, infos = self._matched_state(detector.state_dict(), pretrained)
        detector.load_state_dict(matched, strict=False)
        print(f"Loaded compact detector weights; truncated {adapted} FFN tensors; {infos}")

    def state_dict(self):
        state = super().state_dict()
        state.pop("uie_criterion", None)
        state["best_detection_metrics"] = self.best_detection_metrics
        state["uie_loss_config"] = {"region_weight": self.joint_args.uie_region_weight, "vgg_weight": self.joint_args.uie_vgg_weight}
        state["sam_uie_config"] = self._joint_module(self.model).enhancer.model_config()
        return state

    def load_state_dict(self, state):
        super().load_state_dict(state)
        if "best_detection_metrics" in state:
            self.best_detection_metrics = state["best_detection_metrics"]

    def train(self):
        super().train()
        enhancer = self._joint_module(self.model).enhancer
        enhancer_param_count = sum(p.numel() for p in enhancer.parameters() if p.requires_grad)
        uie_groups = [g for g in self.optimizer.param_groups if g.get("joint_uie")]
        grouped_count = sum(p.numel() for g in uie_groups for p in g["params"])
        if len(uie_groups) != 1 or grouped_count != enhancer_param_count:
            raise RuntimeError(
                f"SAM UIE optimizer mismatch: expected {enhancer_param_count}, got {grouped_count}"
            )
        self.uie_loader = build_paired_loader(
            self.joint_args.uie_train_input,
            self.joint_args.uie_train_target,
            self.joint_args.uie_resize,
            self.joint_args.uie_batch_size,
            self.joint_args.uie_num_workers,
            distributed=True,
            shuffle=True,
            region_dir=self.joint_args.uie_train_regions,
        )
        self.uie_criterion = build_uie_loss(self.device, self.joint_args.uie_region_weight, self.joint_args.uie_vgg_weight)
        print(
            f"Pretrained SAM UIE optimizer group: {grouped_count} parameters, "
            f"lr={uie_groups[0]['lr']}"
        )
        print(f"Independent paired UIE images: {len(self.uie_loader.dataset)}")
        print(f"V2 loss: detection + {self.joint_args.uie_loss_weight} * UIE (no teacher)")

    @staticmethod
    def _joint_module(module):
        return dist_utils.de_parallel(module)

    @staticmethod
    def _limit_loader(loader, max_steps):
        if max_steps <= 0:
            return loader

        class LimitedLoader:
            def __iter__(self):
                return itertools.islice(loader, max_steps)

            def __len__(self):
                return min(len(loader), max_steps)

        return LimitedLoader()

    def _set_preview(self, module, mode, epoch):
        self._joint_module(module).set_preview_context(mode, epoch)

    def _save_best(self, stage, epoch, metric, evaluated_module):
        checkpoint_path = self.output_dir / f"best_{stage}.pth"
        uie_path = self.output_dir / f"best_{stage}_uie.pth"
        state = self.state_dict()
        state["best_detection_metric"] = {
            "name": "AP50:95",
            "value": metric,
            "epoch": epoch,
            "stage": stage,
        }
        dist_utils.save_on_master(state, checkpoint_path)
        enhancer = self._joint_module(evaluated_module).enhancer
        uie_state = {
            "state_dict": enhancer.state_dict(),
            "model_config": enhancer.model_config(),
            "epoch": epoch,
            "best_detection_metric": metric,
            "detection_metric_name": "AP50:95",
            "stage": stage,
        }
        dist_utils.save_on_master(uie_state, uie_path)
        print(
            f"Saved V2 best {stage}: AP50:95={metric:.6f}, "
            f"joint={checkpoint_path}, SAM UIE={uie_path}"
        )

    def fit(self):
        self.train()
        args = self.cfg
        start_epoch = self.last_epoch + 1
        start_time = time.time()
        stop_epoch = self.train_dataloader.collate_fn.stop_epoch

        for epoch in range(start_epoch, args.epochs):
            self.train_dataloader.set_epoch(epoch)
            if dist_utils.is_dist_available_and_initialized():
                self.train_dataloader.sampler.set_epoch(epoch)
                if self.uie_loader.sampler is not None:
                    self.uie_loader.sampler.set_epoch(epoch)

            if epoch == stop_epoch and (self.output_dir / "best_stg1.pth").is_file():
                self.load_resume_state(str(self.output_dir / "best_stg1.pth"))
                if self.ema:
                    self.ema.decay = self.train_dataloader.collate_fn.ema_restart_decay

            self._set_preview(self.model, "train", epoch)
            train_stats = train_one_epoch_joint(
                self.model,
                self.criterion,
                self.train_dataloader,
                self.uie_loader,
                self.uie_criterion,
                self.optimizer,
                self.device,
                epoch,
                uie_loss_weight=self.joint_args.uie_loss_weight,
                epochs=args.epochs,
                max_norm=args.clip_max_norm,
                print_freq=args.print_freq,
                ema=self.ema,
                scaler=self.scaler,
                lr_warmup_scheduler=self.lr_warmup_scheduler,
                writer=self.writer,
                max_train_steps=self.joint_args.max_train_steps,
            )
            if self.lr_warmup_scheduler is None or self.lr_warmup_scheduler.finished():
                self.lr_scheduler.step()
            self.last_epoch += 1

            if self.output_dir:
                dist_utils.save_on_master(self.state_dict(), self.output_dir / "last.pth")
                if (epoch + 1) % args.checkpoint_freq == 0:
                    dist_utils.save_on_master(
                        self.state_dict(), self.output_dir / f"checkpoint{epoch:04d}.pth"
                    )

            evaluated_module = self.ema.module if self.ema else self.model
            self._set_preview(evaluated_module, "val", epoch)
            val_loader = self._limit_loader(
                self.val_dataloader, self.joint_args.max_val_steps
            )
            test_stats, coco_evaluator = evaluate(
                evaluated_module,
                self.criterion,
                self.postprocessor,
                val_loader,
                self.evaluator,
                self.device,
                epoch,
                False,
                output_dir=self.output_dir,
            )
            metric = test_stats["coco_eval_bbox"][0]
            stage = "stg2" if epoch >= stop_epoch else "stg1"
            if metric > self.best_detection_metrics[stage]:
                self.best_detection_metrics[stage] = metric
                self._save_best(stage, epoch, metric, evaluated_module)

            log_stats = {
                **{f"train_{key}": value for key, value in train_stats.items()},
                **{f"test_{key}": value for key, value in test_stats.items()},
                "epoch": epoch,
                "best_detection_metrics": self.best_detection_metrics,
            }
            if self.output_dir and dist_utils.is_main_process():
                log_dir = Path(__file__).resolve().parents[1] / "logs" / self.output_dir.name
                log_dir.mkdir(parents=True, exist_ok=True)
                with (log_dir / "log_v2_joint.txt").open("a") as file:
                    file.write(json.dumps(log_stats) + "\n")
                if coco_evaluator is not None:
                    (self.output_dir / "eval").mkdir(exist_ok=True)
                    if "bbox" in coco_evaluator.coco_eval:
                        torch.save(
                            coco_evaluator.coco_eval["bbox"].eval,
                            self.output_dir / "eval" / "latest_v2_joint.pth",
                        )
        print(
            "V2 joint training time "
            + str(datetime.timedelta(seconds=int(time.time() - start_time)))
        )

    def val(self):
        self.eval()
        module = self.ema.module if self.ema else self.model
        self._set_preview(module, "test", -1)
        val_loader = self._limit_loader(
            self.val_dataloader, self.joint_args.max_val_steps
        )
        test_stats, coco_evaluator = evaluate(
            module,
            self.criterion,
            self.postprocessor,
            val_loader,
            self.evaluator,
            self.device,
            epoch=-1,
            use_wandb=False,
            output_dir=self.output_dir,
        )
        if self.output_dir and coco_evaluator is not None:
            dist_utils.save_on_master(
                coco_evaluator.coco_eval["bbox"].eval,
                self.output_dir / "eval_v2_joint.pth",
            )
        print(f"V2 joint validation stats: {test_stats}")
