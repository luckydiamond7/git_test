"""N5 local solver with continuous, decaying final-stage training."""
import datetime,json,math,time
from pathlib import Path
import torch
from src.misc import dist_utils
from src.solver._solver import BaseSolver
from src.solver.det_engine import evaluate
from .det_engine import train_one_epoch


def tail_lr_factor(epoch,start,epochs,final_ratio):
    if epoch<start:return 1.
    progress=min(max((epoch-start)/max(epochs-start-1,1),0.),1.)
    return final_ratio+(1-final_ratio)*.5*(1+math.cos(math.pi*progress))


class DetSolver(BaseSolver):
    def fit(self):
        self.train();args=self.cfg
        self.best_global=getattr(self,'best_global',-1.)
        self.best_stages=getattr(self,'best_stages',{})
        self.stage2_base_lrs=getattr(self,'stage2_base_lrs',None)
        stage_start=self.train_dataloader.collate_fn.stop_epoch
        ratio=args.yaml_cfg['stage2_final_lr_ratio']
        if not 0<ratio<=1:raise ValueError('stage2_final_lr_ratio must be in (0,1]')
        logdir=Path(args.yaml_cfg.get('metrics_dir',str(Path(__file__).resolve().parents[1]/'logs/D_FINE_N_UIE_Ours_N_5')))
        logdir.mkdir(parents=True,exist_ok=True)
        if self.use_wandb:
            import wandb
            wandb.init(project=args.yaml_cfg['project_name'],name=args.yaml_cfg['exp_name'],config=args.yaml_cfg)
        print('Start training N5; parameters:',sum(p.numel() for p in self.model.parameters()),flush=True)
        print('Stage 2: continuous weights/optimizer/EMA, cosine LR; no checkpoint rewinds',flush=True)
        start=time.time()
        for epoch in range(self.last_epoch+1,args.epochs):
            self.train_dataloader.set_epoch(epoch)
            if dist_utils.is_dist_available_and_initialized():self.train_dataloader.sampler.set_epoch(epoch)
            if epoch>=stage_start:
                if self.stage2_base_lrs is None:self.stage2_base_lrs=[g['lr'] for g in self.optimizer.param_groups]
                factor=tail_lr_factor(epoch,stage_start,args.epochs,ratio)
                for group,base in zip(self.optimizer.param_groups,self.stage2_base_lrs):group['lr']=base*factor
                print(f'Continuous stage2 epoch={epoch+1}, lr_factor={factor:.6f}',flush=True)
            train_stats=train_one_epoch(self.model,self.criterion,self.train_dataloader,self.optimizer,self.device,epoch,
                gradient_accumulation_steps=args.yaml_cfg['gradient_accumulation_steps'],epochs=args.epochs,
                max_norm=args.clip_max_norm,print_freq=args.print_freq,ema=self.ema,scaler=self.scaler,
                lr_warmup_scheduler=self.lr_warmup_scheduler,writer=self.writer,use_wandb=self.use_wandb,
                output_dir=self.output_dir)
            if self.lr_warmup_scheduler is None or self.lr_warmup_scheduler.finished():self.lr_scheduler.step()
            self.last_epoch=epoch
            module=self.ema.module if self.ema else self.model
            tests,evaluator=evaluate(module,self.criterion,self.postprocessor,self.val_dataloader,
                self.evaluator,self.device,epoch,self.use_wandb,output_dir=self.output_dir)
            ap=tests['coco_eval_bbox'];stage='stage2' if epoch>=stage_start else 'stage1'
            stage_improved=ap[0]>self.best_stages.get(stage,-1.)
            global_improved=ap[0]>self.best_global
            if stage_improved:self.best_stages[stage]=ap[0]
            if global_improved:self.best_global=ap[0]
            summary=dict(epoch=epoch+1,mAP50_95=ap[0],AP50=ap[1],AP75=ap[2],AP_small=ap[3],AP_medium=ap[4],AP_large=ap[5])
            if dist_utils.is_main_process():
                self.output_dir.mkdir(parents=True,exist_ok=True)
                (self.output_dir/'latest_metrics.json').write_text(json.dumps(summary,indent=2))
                if global_improved:(self.output_dir/'best_metrics.json').write_text(json.dumps(summary,indent=2))
                log={**{f'train_{k}':v for k,v in train_stats.items()},**{f'test_{k}':v for k,v in tests.items()},'epoch':epoch}
                with (logdir/'metrics.jsonl').open('a') as f:f.write(json.dumps(log)+'\n')
                state=self.state_dict()
                dist_utils.save_on_master(state,self.output_dir/'last.pth')
                if global_improved:dist_utils.save_on_master(state,self.output_dir/'best.pth')
                if stage_improved:dist_utils.save_on_master(state,self.output_dir/('best_stg2.pth' if stage=='stage2' else 'best_stg1.pth'))
                if (epoch+1)%args.checkpoint_freq==0:dist_utils.save_on_master(state,self.output_dir/f'checkpoint{epoch:04}.pth')
                if evaluator is not None and 'bbox' in evaluator.coco_eval:
                    (self.output_dir/'eval').mkdir(exist_ok=True)
                    torch.save(evaluator.coco_eval['bbox'].eval,self.output_dir/'eval/latest.pth')
            if self.writer:
                for i,value in enumerate(ap):self.writer.add_scalar(f'Test/coco_eval_bbox_{i}',value,epoch)
            if self.use_wandb:wandb.log({'mAP50_95':ap[0],'epoch':epoch})
            print(f'Epoch {epoch+1}: mAP50:95={ap[0]*100:.4f}% AP50={ap[1]*100:.4f}% AP75={ap[2]*100:.4f}% best={self.best_global*100:.4f}%',flush=True)
        print('Training time',str(datetime.timedelta(seconds=int(time.time()-start))),flush=True)

    def val(self):
        self.eval()

        module = self.ema.module if self.ema else self.model
        test_stats, coco_evaluator = evaluate(
            module,
            self.criterion,
            self.postprocessor,
            self.val_dataloader,
            self.evaluator,
            self.device,
            epoch=-1,
            use_wandb=False,
        )

        if self.output_dir:
            dist_utils.save_on_master(
                coco_evaluator.coco_eval["bbox"].eval, self.output_dir / "eval.pth"
            )

        return
