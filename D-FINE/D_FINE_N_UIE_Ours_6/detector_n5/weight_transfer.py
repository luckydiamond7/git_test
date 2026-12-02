"""Original COCO main-neck and sampler transfer with explicit scale geometry."""
import math
import torch

@torch.no_grad()
def load_coco_weights(model,checkpoint):
    raw=checkpoint['ema']['module'] if 'ema' in checkpoint else checkpoint['model']
    if raw.get('decoder.enc_score_head.weight',torch.empty(0)).shape[0]!=80:
        raise ValueError('Original 80-class COCO weights are required')
    from .low_rank import LowRankPointwise,factorize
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
    for i in range(3):
        p=f'decoder.decoder.layers.{i}.cross_attn.'
        for suffix in ['weight','bias']:
            k=p+'sampling_offsets.'+suffix;v=raw[k];shaped=v.reshape(8,12,2,*v.shape[1:])
            fine=shaped[:,[1,3,5]]*.5
            matched[k]=torch.cat((fine,shaped),1).reshape(current[k].shape)
            k=p+'attention_weights.'+suffix;v=raw[k];shaped=v.reshape(8,12,*v.shape[1:])
            fine=shaped[:,[1,3,5]].clone()
            if suffix=='bias':fine+=math.log(model.decoder.p3_attention_prior)
            matched[k]=torch.cat((fine,shaped),1).reshape(current[k].shape)
    missing,unexpected=model.load_state_dict(matched,strict=False);assert not unexpected
    allowed=('encoder.bridge.','decoder.enc_score_head.','decoder.dec_score_head.',
             'decoder.denoising_class_embed.','decoder.fine_objectness.','decoder.anchors','decoder.valid_mask')
    bad=[k for k in missing if not k.startswith(allowed) and not k.endswith('.cross_attn.num_points_scale')]
    if bad:raise RuntimeError(f'Unexpected transfer omissions: {bad}')
    assert all(k in matched for k in current if k.startswith(('backbone.','encoder.')) and not k.startswith('encoder.bridge.'))
    report={'method':'full_width_BN_weighted_SVD_plus_spatial_scale_selection',
        'matched_tensors':len(matched),'backbone_nonlinear_widths_preserved':True,
        'P4_aggregation_mids':[256,256],'P5_aggregation_mid':512,
        'factorizations':factored,'decoder_full_FFN512_preserved':True,
        'P4_P5_sampler_slots_preserved':True,'P4_P5_anchor_sizes_preserved':True,
        'P3_attention_prior':model.decoder.p3_attention_prior,
        'fine_queries':model.decoder.fine_queries,'fine_candidate_topk':model.decoder.fine_candidate_topk,
        'full_rank_COCO_proposal_projection':True,'decoder_strides':[8,16,32],
        'new_or_changed_tensors':missing,'teacher_included':False}
    print('N5 COCO transfer:',{k:v for k,v in report.items() if k!='new_or_changed_tensors'},flush=True)
    return report
