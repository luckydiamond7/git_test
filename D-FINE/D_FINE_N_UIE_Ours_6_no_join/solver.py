"""Independent enhancement/detection optimizers with the Ours_6_no_join_1 stage protocol."""

import copy
import datetime
import json
import time
from pathlib import Path

import torch

from src.misc import dist_utils
from D_FINE_N_UIE_Ours_6_no_join.det_engine import evaluate

from .base_solver import IndependentBaseSolver
from .task_ema import TaskEMA
from .components import build_paired_loader, build_uie_loss
from .independent_optim import split_optimizers, mirror_schedules
from .independent_engine import train_one_epoch_independent
from .detector_n5.model import ARCHITECTURE as DETECTOR_ARCHITECTURE
from .detector_n5.weight_transfer import load_coco_weights
from .detector_n5.initialization import initialize_subspaces

INDEPENDENT_ARCHITECTURE='OURS6_NO_JOIN_1_DETECTOR_ACCUMULATION4'

class N5IndependentSolver(IndependentBaseSolver):
    def _setup(self):
        super()._setup()
        if self.ema is not None:
            self.ema = TaskEMA(self.ema)

    def load_tuning_state(self,path):
        allowed=Path(__file__).resolve().parents[1]/'weights/dfine_n_coco.pth'
        if Path(path).resolve()!=allowed.resolve():
            raise ValueError('Only original weights/dfine_n_coco.pth may initialize detection')
        checkpoint=torch.load(path,map_location='cpu')
        detector=self._joint_module(self.model).detector
        self.detector_transfer_report=load_coco_weights(detector,checkpoint)
        self.detector_transfer_report['subspace_initialization']=initialize_subspaces(
            detector,checkpoint,self.cfg.yaml_cfg['train_dataloader']['dataset']['img_folder'],
            **self.cfg.yaml_cfg['subspace_initialization'])
        log_dir=Path(__file__).resolve().parents[1]/'logs'/Path(self.cfg.output_dir).name
        log_dir.mkdir(parents=True,exist_ok=True)
        (log_dir/'detector_initialization.json').write_text(json.dumps(self.detector_transfer_report,indent=2))

    def detector_settings(self):
        y=self.cfg.yaml_cfg
        return {k:y[k] for k in ['num_classes','DFINE','criterion','Ours6NoJoin1N5Backbone','Ours6NoJoin1N5Encoder',
                                 'Ours6NoJoin1N5Decoder','Ours6NoJoin1N5Criterion','subspace_initialization']}

    def state_dict(self):
        state=super().state_dict()
        state.update(architecture=INDEPENDENT_ARCHITECTURE,detector_architecture=DETECTOR_ARCHITECTURE,
            detector_settings=self.detector_settings(),optimizer_step_policy='detector_accumulation_uie_batchwise',
            gradient_accumulation_steps=4,
            detector_transfer_report=getattr(self,'detector_transfer_report',None))
        return state

    def load_state_dict(self,state):
        if state.get('architecture')!=INDEPENDENT_ARCHITECTURE or state.get('detector_architecture')!=DETECTOR_ARCHITECTURE:
            raise ValueError('Resume/test requires an Ours_6_no_join_1 checkpoint')
        if state.get('detector_settings')!=self.detector_settings():
            raise ValueError('Ours_6_no_join_1 checkpoint and detector/loss settings disagree')
        if state.get('optimizer_step_policy')!='detector_accumulation_uie_batchwise' or state.get('gradient_accumulation_steps')!=4:
            raise ValueError('Checkpoint detection accumulation setting differs')
        if hasattr(self, 'uie_optimizer'):
            required = ['optimizer', 'uie_optimizer', 'lr_scheduler', 'uie_lr_scheduler',
                        'lr_warmup_scheduler', 'uie_lr_warmup_scheduler']
            if self.scaler is not None:
                required += ['scaler', 'uie_scaler']
            missing = [key for key in required if key not in state]
            if missing:
                raise ValueError(f'Incomplete independent-task training checkpoint: {missing}')
        expected_loss = dict(region_weight=self.joint_args.uie_region_weight,
                             vgg_weight=self.joint_args.uie_vgg_weight,
                             uie_loss_weight=self.joint_args.uie_loss_weight)
        if state.get('uie_loss_config') != expected_loss:
            raise ValueError('Enhancement loss settings differ from the checkpoint')
        super().load_state_dict(state)
        self.detector_transfer_report=state.get('detector_transfer_report')

    def train(self):
        if self.cfg.yaml_cfg.get('gradient_accumulation_steps') != 4:
            raise ValueError('This version requires gradient_accumulation_steps=4')
        self._setup()
        configured = self.cfg.optimizer
        self.optimizer, self.uie_optimizer = split_optimizers(configured, self.model)
        self.cfg._optimizer = self.optimizer
        self.lr_scheduler = self.cfg.lr_scheduler
        self.lr_warmup_scheduler = self.cfg.lr_warmup_scheduler
        self.uie_lr_scheduler, self.uie_lr_warmup_scheduler = mirror_schedules(
            self.uie_optimizer, self.lr_scheduler, self.lr_warmup_scheduler,
            self.cfg.yaml_cfg,
        )
        self.uie_scaler = copy.deepcopy(self.scaler)
        self.train_dataloader = dist_utils.warp_loader(
            self.cfg.train_dataloader, shuffle=self.cfg.train_dataloader.shuffle)
        self.val_dataloader = dist_utils.warp_loader(
            self.cfg.val_dataloader, shuffle=self.cfg.val_dataloader.shuffle)
        self.evaluator = self.cfg.evaluator
        if self.cfg.resume:
            self.load_resume_state(self.cfg.resume)
        args = self.joint_args
        self.uie_loader = build_paired_loader(
            args.uie_train_input, args.uie_train_target, args.uie_resize,
            args.uie_batch_size, args.uie_num_workers, distributed=True,
            shuffle=True, region_dir=args.uie_train_regions,
        )
        self.uie_criterion = build_uie_loss(
            self.device, args.uie_region_weight, args.uie_vgg_weight)
        print(f'Independent LSUI paired images: {len(self.uie_loader.dataset)}')
        print('NO JOIN: detection loss -> detector optimizer only; '
              'LSUI enhancement loss -> enhancement optimizer only')
        print('Two separate scalers/schedules, per-task clipping; '
              'detector accumulation=4; enhancement updates every physical batch')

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
        dist_utils.save_on_master(
            {
                "state_dict": enhancer.state_dict(),
                "model_config": enhancer.model_config(),
                "epoch": epoch,
                "best_detection_metric": metric,
                "detection_metric_name": "AP50:95",
                "stage": stage,
            },
            uie_path,
        )
        print(
            f"Saved Ours_6_no_join_1 best {stage}: AP50:95={metric:.6f}, "
            f"pipeline={checkpoint_path}, SAM UIE={uie_path}"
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
            train_stats = train_one_epoch_independent(
                self.model,
                self.criterion,
                self.train_dataloader,
                self.uie_loader,
                self.uie_criterion,
                self.optimizer,
                self.device,
                epoch,
                gradient_accumulation_steps=self.cfg.yaml_cfg['gradient_accumulation_steps'],
                uie_optimizer=self.uie_optimizer,
                uie_scaler=self.uie_scaler,
                uie_lr_warmup_scheduler=self.uie_lr_warmup_scheduler,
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
            if self.uie_lr_warmup_scheduler is None or self.uie_lr_warmup_scheduler.finished():
                self.uie_lr_scheduler.step()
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
                            self.output_dir / "eval" / "latest_independent.pth",
                        )

        print(
            "Ours_6_no_join_1 N_5 independent training time "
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
                self.output_dir / "eval_independent.pth",
            )
        print(f"Ours_6_no_join_1 N_5 independent validation stats: {test_stats}")
