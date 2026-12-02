"""Count complete 640x640 graph; include a conservative CAF/DySample reserve."""
import argparse, copy, json, sys
from pathlib import Path
import torch
from calflops import calculate_flops
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from D_FINE_N_UIE_Ours_N_5 import model as modules
from D_FINE_N_UIE_Ours_N_5.weight_transfer import load_coco_weights
from src.core import YAMLConfig
from D_FINE_N_UIE_Ours_N_5.caf import CAF,CAF_Down
from src.zoo.dfine.dfine_decoder import MSDeformableAttention


def measure(model, height=640, width=640, deploy=True):
    original_params=sum(p.numel() for p in model.parameters())
    measured=copy.deepcopy(model).cpu().eval()
    measured.encoder.eval_spatial_size=[height,width]
    for i in measured.encoder.use_encoder_idx:
        stride=measured.encoder.feat_strides[i]
        setattr(measured.encoder,f'pos_embed{i}',measured.encoder.build_2d_sincos_position_embedding(
            width//stride,height//stride,measured.encoder.hidden_dim,measured.encoder.pe_temperature))
    measured.decoder.eval_spatial_size=[height,width]
    anchors,valid=measured.decoder._generate_anchors()
    measured.decoder.anchors=anchors;measured.decoder.valid_mask=valid
    if deploy:measured.deploy()
    extra=[0];handles=[]
    def dynamic_hook(mod, inputs, output):
        # Eight operations per bilinear output + coordinate/scoping reserve.
        extra[0]+=output.numel()*12
    def attention_hook(mod, inputs, output):
        # Means, channel scaling and the outer residual additions.
        extra[0]+=sum(x.numel() for x in inputs[0])*8
    def sample_hook(mod, inputs, output):
        extra[0]+=output.numel()*sum(mod.num_points_list)*12
    for mod in measured.modules():
        if isinstance(mod,modules.SpatialScaleSelection):handles.append(mod.register_forward_hook(lambda m,i,o: extra.__setitem__(0,extra[0]+o.numel()*24)))
        if isinstance(mod,MSDeformableAttention):handles.append(mod.register_forward_hook(sample_hook))
        if isinstance(mod,modules.DenseBottleneck):handles.append(mod.register_forward_hook(lambda m,i,o: extra.__setitem__(0,extra[0]+o.numel()*8)))
        if isinstance(mod,modules.DySample):handles.append(mod.register_forward_hook(dynamic_hook))
        if isinstance(mod,(CAF,CAF_Down)):handles.append(mod.register_forward_hook(attention_hook))
    try:
        flops,macs,tool_params=calculate_flops(model=measured,input_shape=(1,3,height,width),
            print_results=False,print_detailed=False,output_as_string=False)
    finally:
        for handle in handles:handle.remove()
    # Hooks run exactly once per forward in this profiler.
    return dict(architecture=getattr(sys.modules[model.decoder.__class__.__module__], 'ARCHITECTURE', 'D_FINE_N_Baseline'), teacher_included=False, training_params=original_params,deployed_params=sum(p.numel() for p in measured.parameters()),
                calflops_flops=int(flops),macs=int(macs),extra_conservative_ops=extra[0],
                budget_flops=int(flops)+extra[0],height=height,width=width,
                gradient_accumulation_steps=4)



def format_profile_report(report):
    """Readable startup summary; FLOPs describe inference, not training backward."""
    height,width=report['height'],report['width']
    training=report['training_params'];deployed=report['deployed_params']
    raw=report['calflops_flops'];reserve=report['extra_conservative_ops'];total=report['budget_flops']
    lines=[
        '',
        '='*72,
        '[模型参数量与 FLOPs / Model Complexity]',
        f"Architecture: {report['architecture']}",
        f'统计输入 / Input: batch=1, 3 x {height} x {width}',
        f'训练模型参数量 / Parameters (training): {training:,} ({training/1e6:.6f} M)',
        f'部署模型参数量 / Parameters (deploy):   {deployed:,} ({deployed/1e6:.6f} M)',
        f'完整推理 FLOPs / FLOPs (total): {total:,} ({total/1e9:.6f} G)',
        f'  calflops: {raw/1e9:.6f} G + 采样/融合等保守运算余量: {reserve/1e9:.6f} G',
        '统计口径: 1 MAC = 2 FLOPs；完整部署推理图，不含训练反向传播。',
        f"梯度累积 / gradient_accumulation_steps: {report['gradient_accumulation_steps']}",
        '='*72,
        '',
    ]
    return '\n'.join(lines)


def baseline_reference(height=640,width=640):
    c=YAMLConfig(str(ROOT/'D_FINE_N_Baseline/dfine_hgnetv2_n_duo_small_baseline.yml'))
    c.yaml_cfg['HGNetv2']['pretrained']=False
    return measure(c.model,height,width)


def enforce_baseline_budget(report,reference=None):
    reference=baseline_reference(report['height'],report['width']) if reference is None else reference
    assert report['training_params']<min(3_000_000,reference['training_params']),report
    assert report['deployed_params']<min(3_000_000,reference['deployed_params']),report
    assert report['calflops_flops']<reference['calflops_flops'],report
    assert report['budget_flops']<min(6_500_000_000,reference['budget_flops']),report
    report['baseline_reference']=reference
    report['baseline_params_and_flops_strictly_lower']=True
    report['lightweight_budget_enforced']=True
    return report


def main():
    p=argparse.ArgumentParser();p.add_argument('-c','--config',required=True)
    p.add_argument('-t','--tuning');p.add_argument('--height',type=int,default=640)
    p.add_argument('--width',type=int,default=640);p.add_argument('--json-output')
    p.add_argument('--baseline',action='store_true');args=p.parse_args()
    cfg=YAMLConfig(args.config);cfg.yaml_cfg['HGNetv2']['pretrained']=False
    model=cfg.model
    if args.tuning and not args.baseline:
        load_coco_weights(model,torch.load(args.tuning,map_location='cpu',weights_only=False))
    report=measure(model,args.height,args.width)
    if not args.baseline:enforce_baseline_budget(report)
    else:report['lightweight_budget_enforced']=False
    print(format_profile_report(report),flush=True)
    print(json.dumps(report,indent=2),flush=True)
    if args.json_output:
        path=Path(args.json_output);path.parent.mkdir(parents=True,exist_ok=True);path.write_text(json.dumps(report,indent=2))


if __name__=='__main__':main()
