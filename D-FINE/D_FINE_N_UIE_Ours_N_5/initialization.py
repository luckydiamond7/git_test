from pathlib import Path
import copy,json
import numpy as np
from PIL import Image
import torch
from .low_rank import LowRankPointwise,factorize
from src.core import YAMLConfig

@torch.no_grad()
def initialize_subspaces(model,checkpoint,train_folder,fit_images=32,check_images=8,samples=128,seed=0):
    if fit_images<1 or check_images<1:raise ValueError('Require disjoint fit/check train subsets')
    raw=checkpoint['ema']['module'] if 'ema' in checkpoint else checkpoint['model']
    root=Path(__file__).resolve().parents[1]
    cfg=YAMLConfig(str(root/'D_FINE_N_Baseline/dfine_hgnetv2_n_duo_small_baseline.yml'))
    cfg.yaml_cfg['HGNetv2']['pretrained']=False;cfg.yaml_cfg['num_classes']=80
    with torch.random.fork_rng(devices=[]):reference=cfg.model.eval().cuda()
    state=reference.state_dict();reference.load_state_dict({k:v for k,v in raw.items() if k in state and v.shape==state[k].shape},strict=False)
    modules=dict(reference.named_modules());targets={n:m for n,m in model.named_modules() if isinstance(m,LowRankPointwise)}
    stats={n:[torch.zeros(m.in_channels,m.in_channels,dtype=torch.float64),torch.zeros(m.in_channels,m.in_channels,dtype=torch.float64)] for n,m in targets.items()}
    phase=[0];handles=[]
    for name in targets:
        def collect(mod,args,out,n=name):
            x=args[0].permute(0,2,3,1).reshape(args[0].shape[0],-1,args[0].shape[1])
            ids=torch.linspace(0,x.shape[1]-1,min(samples,x.shape[1]),device=x.device).long()
            x=x[:,ids].reshape(-1,x.shape[-1]).double().cpu()
            stats[n][phase[0]].addmm_(x.T,x)
        handles.append(modules[name].register_forward_hook(collect))
    paths=sorted(p for p in Path(train_folder).iterdir() if p.suffix.lower() in ['.jpg','.jpeg','.png','.bmp'])
    if len(paths)<fit_images+check_images:raise ValueError('Not enough training images')
    order=np.random.default_rng(seed).permutation(len(paths))[:fit_images+check_images]
    selected=[paths[i] for i in order]
    try:
        for group in [0,1]:
            phase[0]=group;subset=selected[:fit_images] if group==0 else selected[fit_images:]
            for start in range(0,len(subset),4):
                images=[]
                for p in subset[start:start+4]:
                    array=np.array(Image.open(p).convert('RGB').resize((640,640),Image.Resampling.BILINEAR),copy=True)
                    images.append(torch.from_numpy(array).permute(2,0,1).float()/255.)
                batch=torch.stack(images).cuda();reference.encoder(reference.backbone(batch))
    finally:
        for h in handles:h.remove()
    reports=[]
    for name,module in targets.items():
        prefix=name.rsplit('.',1)[0]+'.';norm='bn' if name.startswith('backbone.') else 'norm'
        scale=(raw[prefix+norm+'.weight']/(raw[prefix+norm+'.running_var']+1e-5).sqrt()).double().abs().clamp_min(1e-3)
        weight=raw[name+'.weight'].flatten(1).double();cov,hold=stats[name]
        cov=cov/cov.diag().mean().clamp_min(1e-20)
        chol=torch.linalg.cholesky(cov+torch.eye(cov.shape[0],dtype=cov.dtype)*.001)
        u,s,vh=torch.linalg.svd((weight*scale[:,None])@chol,full_matrices=False)
        rank=module.rank;root_s=s[:rank].sqrt()
        left=(u[:,:rank]*root_s)/scale[:,None]
        right=torch.linalg.solve_triangular(chol.T,(root_s[:,None]*vh[:rank]).T,upper=True).T
        old=module.expand.weight.flatten(1).double().cpu()@module.reduce.weight.flatten(1).double().cpu()
        new=left@right
        def error(approx):
            diff=(weight-approx)*scale[:,None];base=weight*scale[:,None]
            return float((((diff@hold)*diff).sum().clamp_min(0)/((base@hold)*base).sum().clamp_min(1e-20)).sqrt())
        before,after=error(old),error(new);accepted=after<=before*1.001
        if accepted:
            module.reduce.weight.copy_(right.float()[:,:,None,None]);module.expand.weight.copy_(left.float()[:,:,None,None])
        reports.append(dict(name=name,rank=rank,check_relative_RMSE_svd=before,check_relative_RMSE_data_aware=after,accepted=accepted))
    del reference,stats;torch.cuda.empty_cache()
    report=dict(protocol='original_COCO_train_images_covariance_SVD',fit_images=fit_images,check_images=check_images,
        image_folder=str(train_folder),fit_names=[p.name for p in selected[:fit_images]],check_names=[p.name for p in selected[fit_images:]],
        seed=seed,samples_per_image=samples,labels_used=False,test_images_used=False,teacher_during_training=False,layers=reports)
    print('N5 data-aware subspaces:',reports,flush=True)
    return report
