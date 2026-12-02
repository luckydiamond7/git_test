"""Original COCO main-neck and sampler transfer with explicit scale geometry."""
import math
import torch

@torch.no_grad()
def load_coco_weights(model,checkpoint):
    raw=checkpoint['ema']['module'] if 'ema' in checkpoint else checkpoint['model']
    if raw.get('decoder.enc_score_head.weight',torch.empty(0)).shape[0]!=80:
        raise ValueError('Original 80-class COCO weights are required')
    from D_FINE_N_UIE_Ours_N_5.low_rank import LowRankPointwise,factorize
    source={k:v for k,v in raw.items()};current=model.state_dict()
    skip={'decoder.anchors','decoder.valid_mask'}
    matched={k:v for k,v in source.items() if k in current and k not in skip and v.shape==current[k].shape}
    factored=[]
    for name,module in model.named_modules():
        if isinstance(module,LowRankPointwise):
            prefix=name.rsplit('.',1)[0]+'.'
            norm='bn' if name.startswith('backbone.') else 'norm'
            scale=raw[prefix+norm+'.weight']/(raw[prefix+norm+'.running_var']+1e-5).sqrt()
            right,left,energy=factorize(raw[name+'.weight'],scale,module.rank)
            matched[name+'.reduce.weight']=right;matched[name+'.expand.weight']=left
            factored.append(dict(name=name,rank=module.rank,BN_weighted_energy=energy))
    missing,unexpected=model.load_state_dict(matched,strict=False);assert not unexpected
    allowed=('encoder.bridge.','decoder.enc_score_head.','decoder.dec_score_head.',
             'decoder.denoising_class_embed.','decoder.fine_objectness.','decoder.anchors','decoder.valid_mask')
    bad=[k for k in missing if not k.startswith(allowed) and not k.endswith('.cross_attn.num_points_scale')]
    if bad:raise RuntimeError(f'Unexpected transfer omissions: {bad}')
    assert all(k in matched for k in current if k.startswith(('backbone.','encoder.')) and not k.startswith('encoder.bridge.'))
    return {"matched": sorted(matched), "factorizations": factored, "new_or_changed_tensors": missing}
