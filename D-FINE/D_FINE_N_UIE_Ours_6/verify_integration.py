"""Real SAM/LSUI backward, exact N_5 equivalence, physical-batch updates."""
import copy,itertools,json,sys
from pathlib import Path
import torch
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from D_FINE_N_UIE_Ours_6.train_joint import build_parser,build_config
from D_FINE_N_UIE_Ours_6.joint_solver import N5JointSolver
from D_FINE_N_UIE_Ours_6.joint_engine import train_one_epoch_joint
from D_FINE_N_UIE_Ours_6.region_data import load_region_labels
from src.core import YAMLConfig
from PIL import Image

class LimitedLoader:
    def __init__(self,loader,count):self.loader=loader;self.count=count
    def __iter__(self):return itertools.islice(self.loader,self.count)
    def __len__(self):return self.count

class CountingAdamW(torch.optim.AdamW):
    def __init__(self,*a,**k):super().__init__(*a,**k);self.calls=0
    def step(self,*a,**k):self.calls+=1;return super().step(*a,**k)

class Counter:
    def __init__(self):self.calls=0
    def update(self,*args):self.calls+=1
    def step(self):self.calls+=1


def main():
    torch.set_num_threads(4);torch.manual_seed(0)
    args=build_parser().parse_args(['-c',str(Path(__file__).with_name('dfine_hgnetv2_n_duo_small.yml')),
        '-t',str(ROOT/'weights/dfine_n_coco.pth'),'--preview-count','0','--save-enhanced-every','0',
        '--output-dir','/tmp/ours6_verify_output','--summary-dir','/tmp/ours6_verify_logs/tensorboard',
        '--uie-num-workers','0','-u','train_dataloader.total_batch_size=2','train_dataloader.num_workers=0',
        'val_dataloader.total_batch_size=2','val_dataloader.num_workers=0'])
    cfg=build_config(args);m=cfg.model
    assert 'gradient_accumulation_steps' not in cfg.yaml_cfg
    initial=torch.load(args.uie_pretrained_checkpoint,map_location='cpu')['state_dict']
    assert all(torch.equal(value,initial[key]) for key,value in m.enhancer.state_dict().items())
    assert sum(p.numel() for p in m.detector.parameters())==2971707
    solver=N5JointSolver(cfg,args);solver.train();loader=solver.train_dataloader;loader.set_epoch(10)
    # Compare original N_5 and its independent Ours_6 copy on identical features.
    from D_FINE_N_UIE_Ours_N_5 import model as original_n5
    n5cfg=YAMLConfig(str(ROOT/'D_FINE_N_UIE_Ours_N_5/config.yml'))
    reference=n5cfg.model.cuda().eval();reference.load_state_dict(m.detector.state_dict(),strict=True)
    images,targets=next(iter(loader));images=images.cuda()
    targets=[{k:v.cuda() if isinstance(v,torch.Tensor) else v for k,v in item.items()} for item in targets]
    m.eval()
    with torch.no_grad():
        enhanced=m.enhance(images,torch.stack([t['sam_labels'] for t in targets])).clamp(0,1)
        actual=m.detector(enhanced);expected=reference(enhanced)
    errors={k:float((actual[k]-expected[k]).abs().max()) for k in actual}
    assert all(v<1e-6 for v in errors.values()),errors
    del reference,actual,expected,enhanced;torch.cuda.empty_cache()
    # Detection supervision alone must reach the shared SAM enhancement network.
    m.train();m.zero_grad(set_to_none=True)
    outputs=m(images,targets=targets)
    losses=solver.criterion(outputs,targets,epoch=10,step=0,global_step=0,epoch_step=len(loader))
    assert 'loss_fine_objectness' in losses and solver.criterion._mal_factor==1.
    detection_loss=sum(losses.values());detection_loss.backward()
    gradients=[p.grad for p in m.enhancer.parameters() if p.grad is not None]
    gradient_sum=sum(float(g.abs().sum()) for g in gradients)
    assert gradients and gradient_sum>0 and all(torch.isfinite(g).all() for g in gradients)
    print('DETECTION_LOSS_REACHES_SAM',float(detection_loss),gradient_sum,flush=True)
    m.zero_grad(set_to_none=True);del outputs,losses,detection_loss,gradients,images,targets
    torch.cuda.empty_cache()
    before={k:v.detach().clone() for k,v in m.enhancer.state_dict().items()};runs={}
    for mode in ['fp32','amp']:
        if mode=='amp':
            amp_cfg=YAMLConfig(str(Path(__file__).with_name('dfine_hgnetv2_n_duo_small.yml')),
                train_dataloader={'total_batch_size':8,'num_workers':0})
            loader=amp_cfg.train_dataloader;loader.set_epoch(10)
        opt=CountingAdamW(m.parameters(),lr=1e-5);ema=Counter();warmup=Counter()
        scaler=torch.cuda.amp.GradScaler(init_scale=32.) if mode=='amp' else None
        stats=train_one_epoch_joint(m,solver.criterion,LimitedLoader(loader,2),solver.uie_loader,
            solver.uie_criterion,opt,solver.device,epoch=10,uie_loss_weight=args.uie_loss_weight,
            max_norm=.1,scaler=scaler,ema=ema,lr_warmup_scheduler=warmup,epochs=100,print_freq=2)
        assert opt.calls==2 and ema.calls==2 and warmup.calls==2,(opt.calls,ema.calls,warmup.calls)
        assert stats['loss_uie']>0 and stats['loss_detection']>0
        assert abs(stats['loss_joint']-(stats['loss_detection']+stats['loss_uie']))<1e-3
        runs[mode]=dict(physical_batch_size=8 if mode=='amp' else 2,batches=2,optimizer_steps=opt.calls,
            EMA_updates=ema.calls,warmup_steps=warmup.calls,loss_joint=stats['loss_joint'])
    assert any(not torch.equal(v,before[k]) for k,v in m.enhancer.state_dict().items())
    assert all(torch.isfinite(v).all() for k,v in m.state_dict().items() if not k.endswith('anchors'))
    state=solver.state_dict();torch.save(state,'/tmp/ours6_verify_output/verify_joint.pth')
    solver.load_state_dict(state)
    try:solver.load_state_dict({'architecture':'old_joint'});raise AssertionError('Old checkpoint accepted')
    except ValueError:pass
    try:solver.load_tuning_state(str(ROOT/'output/D_FINE_N_UIE_Ours_N_5/best.pth'));raise AssertionError('Trained detector accepted')
    except ValueError:pass
    # Audit SAM coverage and source dimensions for every DUO-small image.
    coverage={}
    for split in ['train','test']:
        ann=json.loads((ROOT/f'data/DUO-small/annotations/instances_{split}.json').read_text())
        for item in ann['images']:
            path=ROOT/f'data/DUO-small/images/{split}'/item['file_name'];labels=load_region_labels(path)
            with Image.open(path) as image:assert labels.shape==(image.height,image.width)
        coverage[split]=len(ann['images'])
    destination=ROOT/'logs/D_FINE_N_UIE_Ours_6_DUO_small/verification.json';destination.parent.mkdir(parents=True,exist_ok=True)
    result=dict(checks_passed=True,enhancer_checkpoint_exact_match=True,N5_identical_output_max_errors=errors,
        detector_params=2971707,detection_loss_gradient_to_enhancer=gradient_sum,physical_batch_updates=runs,
        SAM_coverage=coverage,trained_detector_initialization_rejected=True,old_joint_checkpoint_rejected=True,
        checkpoint_round_trip=True,enhancer_updates=True,LSUI_supervision_preserved=True)
    destination.write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2),flush=True)

if __name__=='__main__':main()
