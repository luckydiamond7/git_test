"""Local fit adapter; historical E2 remains unchanged."""
import datetime
import json
import time
from pathlib import Path
import torch
from src.misc import dist_utils
from D_FINE_N_UIE_Ours_6.det_engine import evaluate
from D_FINE_N_UIE_Ours_6.joint_solver import N5JointSolver, JOINT_ARCHITECTURE, DETECTOR_ARCHITECTURE
from D_FINE_N_UIE_Ours_6.base_joint_solver import LiteUIEJointSolver
from D_FINE_N_UIE_Ours_6.joint_engine import train_one_epoch_joint as physical_batch_epoch
from .joint_engine import train_one_epoch_joint


class AccumulationSolver(N5JointSolver):
    @property
    def accumulation_steps(self):
        return self.cfg.yaml_cfg.get('gradient_accumulation_steps', 1)

    @property
    def step_policy(self):
        return 'every_physical_batch' if self.accumulation_steps == 1 else 'joint_gradient_accumulation'

    def state_dict(self):
        state = super().state_dict()
        state['gradient_accumulation_steps'] = self.accumulation_steps
        state['optimizer_step_policy'] = self.step_policy
        return state

    def load_state_dict(self, state):
        if state.get('architecture') != JOINT_ARCHITECTURE or state.get('detector_architecture') != DETECTOR_ARCHITECTURE:
            raise ValueError('Expected an Ours_6 architecture checkpoint')
        if state.get('detector_settings') != self.detector_settings():
            raise ValueError('Checkpoint detector/loss settings disagree')
        if (state.get('gradient_accumulation_steps', 1) != self.accumulation_steps or
                state.get('optimizer_step_policy') != self.step_policy):
            raise ValueError('Cannot resume with a different gradient accumulation protocol')
        LiteUIEJointSolver.load_state_dict(self, state)
        self.detector_transfer_report = state.get('detector_transfer_report')

    def fit(self):
        self.train()
        train_epoch = (train_one_epoch_joint if self.accumulation_steps > 1 else physical_batch_epoch)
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
            train_stats = train_epoch(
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
                gradient_accumulation_steps=self.accumulation_steps,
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
                with (log_dir / "metrics.jsonl").open("a") as file:
                    file.write(json.dumps(log_stats) + "\n")
                if coco_evaluator is not None:
                    (self.output_dir / "eval").mkdir(exist_ok=True)
                    if "bbox" in coco_evaluator.coco_eval:
                        torch.save(
                            coco_evaluator.coco_eval["bbox"].eval,
                            self.output_dir / "eval" / "latest_joint.pth",
                        )

        print(
            "Ours_6 N_5 joint training time "
            + str(datetime.timedelta(seconds=int(time.time() - start_time)))
        )
