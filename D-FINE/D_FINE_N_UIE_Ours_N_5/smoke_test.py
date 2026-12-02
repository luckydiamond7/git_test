"""Real DUO-small loss/backward, accumulation=4, deploy and weight checks."""
import copy, itertools, json, sys
from pathlib import Path
import torch
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from D_FINE_N_UIE_Ours_N_5 import model as modules
from D_FINE_N_UIE_Ours_N_5.weight_transfer import load_coco_weights
from D_FINE_N_UIE_Ours_N_5.det_engine import train_one_epoch
from src.core import YAMLConfig

class LimitedLoader:
    def __init__(self, loader, n):self.loader,self.n=loader,n
    def __len__(self):return self.n
    def __iter__(self):return itertools.islice(self.loader,self.n)

class CountingAdamW(torch.optim.AdamW):
    def __init__(self,*args,**kwargs):super().__init__(*args,**kwargs);self.calls=0
    def step(self,*args,**kwargs):self.calls+=1;return super().step(*args,**kwargs)

class CountEMA:
    def __init__(self):self.calls=0
    def update(self,model):self.calls+=1

class CountWarmup:
    def __init__(self):self.calls=0
    def step(self):self.calls+=1


def main():
    torch.set_num_threads(4);torch.manual_seed(0)
    cfg=YAMLConfig(str(Path(__file__).with_name('config.yml')),
        train_dataloader={'total_batch_size':2,'num_workers':0},val_dataloader={'total_batch_size':2,'num_workers':0})
    assert cfg.yaml_cfg['gradient_accumulation_steps']==4
    m=cfg.model
    assert len(m.backbone.stages[2].blocks)==2
    assert m.decoder.hidden_dim==128 and m.decoder.feat_strides==[8,16,32]
    report=load_coco_weights(m,torch.load(ROOT/'weights/dfine_n_coco.pth',map_location='cpu'))
    from D_FINE_N_UIE_Ours_N_5.initialization import initialize_subspaces
    initialize_subspaces(m,torch.load(ROOT/'weights/dfine_n_coco.pth',map_location='cpu'),
                         cfg.yaml_cfg['train_dataloader']['dataset']['img_folder'],**cfg.yaml_cfg['subspace_initialization'])
    device=torch.device('cuda');m.to(device)
    loader=cfg.train_dataloader;loader.set_epoch(0);criterion=cfg.criterion.to(device)
    p2_weight=m.encoder.bridge.p2_proj.conv.weight.detach().clone()
    backbone_weight=m.backbone.stages[0].layers[0].conv.weight if hasattr(m.backbone.stages[0],'layers') else m.backbone.stages[0].blocks[0].layers[0].conv.weight
    before=backbone_weight.detach().clone()
    caf_before=m.encoder.bridge.caf_p2.conv3.weight.detach().clone()
    down_before=m.encoder.bridge.p2_depth.conv.weight.detach().clone()
    sample_before=m.encoder.bridge.caf_p3.up.offset.weight.detach().clone()
    fine_before=m.encoder.bridge.fine_proj.conv.weight.detach().clone()
    p3_before=m.encoder.bridge.p3_proj.conv.weight.detach().clone()
    gate_before=m.encoder.bridge.down_p4.conv1x1.norm.weight.detach().clone()
    objectness_before=m.decoder.fine_objectness.weight.detach().clone()
    factor_before=m.backbone.stages[2].blocks[1].aggregation[0].conv.reduce.weight.detach().clone()
    scale_before=m.encoder.bridge.scale_selection.gain.detach().clone()
    scale_logits_before=m.encoder.bridge.scale_selection.logits.weight.detach().clone()
    results={}
    for mode in ['fp32','amp']:
        opt=CountingAdamW(m.parameters(),lr=1e-5);ema=CountEMA();warmup=CountWarmup()
        scaler=torch.cuda.amp.GradScaler(init_scale=32.) if mode=='amp' else None
        stats=train_one_epoch(m,criterion,LimitedLoader(loader,4),opt,device,epoch=0 if mode=='fp32' else 10,
            use_wandb=False,max_norm=.1,gradient_accumulation_steps=4,scaler=scaler,
            ema=ema,lr_warmup_scheduler=warmup,print_freq=4,epochs=100)
        assert criterion._hf_factor==(.05 if mode=='fp32' else .5)
        assert opt.calls==1 and ema.calls==1 and warmup.calls==1
        assert all(torch.isfinite(v).all() for k, v in m.state_dict().items() if not k.endswith("anchors")), [k for k,v in m.state_dict().items() if not k.endswith("anchors") and not torch.isfinite(v).all()]
        results[mode]={'loss':stats['loss'],'optimizer_calls':opt.calls,'ema_calls':ema.calls,'warmup_calls':warmup.calls}
    assert criterion._mal_factor==1.
    assert not torch.equal(factor_before,m.backbone.stages[2].blocks[1].aggregation[0].conv.reduce.weight)
    assert not torch.equal(scale_before,m.encoder.bridge.scale_selection.gain)
    assert not torch.equal(scale_logits_before,m.encoder.bridge.scale_selection.logits.weight)
    assert stats['loss_giou']>0 and stats['loss_bbox']>0
    assert not torch.equal(caf_before,m.encoder.bridge.caf_p2.conv3.weight)
    assert not torch.equal(down_before,m.encoder.bridge.p2_depth.conv.weight)
    assert not torch.equal(sample_before,m.encoder.bridge.caf_p3.up.offset.weight)
    assert not torch.equal(fine_before,m.encoder.bridge.fine_proj.conv.weight)
    assert not torch.equal(p3_before,m.encoder.bridge.p3_proj.conv.weight)
    assert not torch.equal(gate_before,m.encoder.bridge.down_p4.conv1x1.norm.weight)
    assert stats['loss_fine_objectness']>0
    assert not torch.equal(objectness_before,m.decoder.fine_objectness.weight)
    assert 'loss_feature_kd' not in stats
    assert not m.encoder._forward_hooks
    assert not torch.equal(p2_weight,m.encoder.bridge.p2_proj.conv.weight)
    assert not torch.equal(before,backbone_weight)
    x=torch.rand(1,3,640,640,device=device)
    # Compare algebraic deployment fusion without TF32 rounding differences.
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    m.eval();deployed=copy.deepcopy(m).deploy()
    with torch.no_grad():
        fa=m.encoder(m.backbone(x));fb=deployed.encoder(deployed.backbone(x))
        feature_errors=[float((u-v).abs().max()) for u,v in zip(fa,fb)]
        assert max(feature_errors)<2e-3,feature_errors
        def proposals(dec,features):
            memory,shapes=dec._get_encoder_input(features)
            proposed,anchors,n=dec._proposal_inputs(memory,shapes)
            encoded=dec.enc_output(proposed)
            scores=dec.enc_score_head(encoded).max(-1).values
            return scores,torch.cat([scores[:,n:].topk(200,dim=-1).indices+n,scores[:,:n].topk(100,dim=-1).indices],1)
        # Hold the foreground shortlist fixed for algebraic fusion verification.
        proposals(m.decoder,fa)
        fixed_fine=m.decoder._last_shortlist_indices.clone()
        original_proposal_inputs=deployed.decoder._proposal_inputs
        def fixed_shortlist(memory,shapes):
            d=deployed.decoder;n=d._fine_tokens
            idx=torch.cat([fixed_fine,torch.arange(n,memory.shape[1],device=memory.device)[None]],1)
            masked=memory*d.valid_mask.to(memory.dtype)
            proposed=masked.gather(1,idx[...,None].expand(-1,-1,128))
            anchors=d.anchors.gather(1,idx[...,None].expand(-1,-1,4))
            return proposed,anchors,fixed_fine.shape[1]
        deployed.decoder._proposal_inputs=fixed_shortlist
        sa,ia=proposals(m.decoder,fa);sb,ib=proposals(deployed.decoder,fb)
        score_error=float((sa-sb).abs().max());assert score_error<2e-4,score_error
        query_order_differences=int((ia!=ib).sum())
        query_set_differences=len(set(ia.flatten().tolist())^set(ib.flatten().tolist()))
        a=m.decoder(fa)
        # Top-k is discontinuous near tied scores in an untrained classifier.
        # Hold the selected proposals fixed to test algebraic deployment fusion.
        original_select=deployed.decoder._select_topk
        def same_proposals(memory,logits,anchors,topk,**kwargs):
            return (memory.gather(1,ia[...,None].expand(-1,-1,memory.shape[-1])),None,
                    anchors.gather(1,ia[...,None].expand(-1,-1,4)))
        deployed.decoder._select_topk=same_proposals
        try:b=deployed.decoder(fb)
        finally:
            deployed.decoder._select_topk=original_select
            deployed.decoder._proposal_inputs=original_proposal_inputs
    assert set(a)=={'pred_logits','pred_boxes'}
    errors={k:float((a[k]-b[k]).abs().max()) for k in ['pred_logits','pred_boxes']}
    assert errors['pred_logits']<2e-3 and errors['pred_boxes']<2e-4,errors
    del deployed
    # Exercise variable-size training where anchors must be regenerated.
    m.train();small=torch.rand(1,3,320,512,device=device)
    targets=[dict(boxes=torch.tensor([[.5,.5,.2,.2]],device=device),labels=torch.tensor([0],device=device))]
    with torch.no_grad():out=m(small,targets=targets)
    assert out['pred_boxes'].shape[-1]==4 and torch.isfinite(out['pred_boxes']).all()
    result={'checks_passed':True,'train_params':sum(p.numel() for p in m.parameters()),
            'accumulation':results,'p2_and_backbone_updated':True,'CAF_CAF_Down_DySample_updated':True,'backbone_spatial_depth_preserved':True,'deploy_fixed_proposal_max_errors':errors,'encoder_deploy_max_errors':feature_errors,
            'encoder_score_deploy_max_error':score_error,'topk_order_differences':query_order_differences,
            'topk_set_symmetric_difference':query_set_differences,
            'variable_training_size':[320,512],'transfer':report}
    destination=ROOT/'logs/D_FINE_N_UIE_Ours_N_5/smoke.json'
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(result,indent=2));print(json.dumps({k:v for k,v in result.items() if k!='transfer'},indent=2),flush=True)

if __name__=='__main__':main()
