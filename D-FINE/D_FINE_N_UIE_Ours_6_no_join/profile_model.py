"""Same-size, same-SAM-map component and full serial deployment measurements."""
import argparse,copy,json,sys
from pathlib import Path
import torch
from torch import nn
from torch.nn import functional as F
from calflops import calculate_flops
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from D_FINE_N_UIE_Ours_6_no_join.detector_n5 import model as detector_modules
from D_FINE_N_UIE_Ours_6_no_join.detector_n5.caf import CAF,CAF_Down
from D_FINE_N_UIE_Ours_6_no_join.sam_region_enhance_net import SAMRegionEnhanceNet,GatedBlock
from src.zoo.dfine.dfine_decoder import MSDeformableAttention

class ProfileSAMForward(nn.Module):
    def __init__(self,model):super().__init__();self.model=model
    def forward(self,image,labels):return self.model(image,sam_labels=labels)


def _compute(module,args):
    extra=[0];handles=[]
    def add(n):extra[0]+=int(n)
    for mod in module.modules():
        if isinstance(mod,MSDeformableAttention):
            handles.append(mod.register_forward_hook(lambda m,i,o:add(o.numel()*sum(m.num_points_list)*12)))
        if isinstance(mod,detector_modules.DenseBottleneck):
            handles.append(mod.register_forward_hook(lambda m,i,o:add(o.numel()*8)))
        if isinstance(mod,detector_modules.DySample):
            handles.append(mod.register_forward_hook(lambda m,i,o:add(o.numel()*12)))
        if isinstance(mod,(CAF,CAF_Down)):
            handles.append(mod.register_forward_hook(lambda m,i,o:add(sum(x.numel() for x in i[0])*8)))
        if isinstance(mod,detector_modules.SpatialScaleSelection):
            handles.append(mod.register_forward_hook(lambda m,i,o:add(o.numel()*24)))
        if isinstance(mod,GatedBlock):
            handles.append(mod.register_forward_hook(lambda m,i,o:add(o.numel()*6)))
        if isinstance(mod,SAMRegionEnhanceNet):
            # Explicit reserve for scatter/gather, RGB statistics and conditioning.
            handles.append(mod.register_forward_hook(lambda m,i,o:add(
                i[0].shape[0]*i[0].shape[-2]*i[0].shape[-1]*(8*m.width+40)
                +i[0].shape[0]*(int(i[1].max())+1)*(4*m.width+32))))
    try:
        with torch.no_grad():
            flops,macs,_=calculate_flops(model=module,args=args,print_results=False,
                print_detailed=False,output_as_string=False)
    finally:
        for h in handles:h.remove()
    return {'calflops_flops':int(flops),'macs':int(macs),'extra_conservative_ops':extra[0],
            'budget_flops':int(flops)+extra[0]}


def profile_inputs(yaml_cfg,height,width):
    from PIL import Image
    import numpy as np
    from D_FINE_N_UIE_Ours_6_no_join.region_data import load_region_labels
    data=yaml_cfg['train_dataloader']['dataset']
    annotation=json.loads(Path(data['ann_file']).read_text())
    path=Path(data['img_folder'])/annotation['images'][0]['file_name']
    labels=load_region_labels(path,data.get('region_dir'))
    labels=F.interpolate(labels[None,None].float(),size=(height,width),mode='nearest')[0].long()
    array=np.array(Image.open(path).convert('RGB').resize((width,height),Image.Resampling.BILINEAR),copy=True)
    image=torch.from_numpy(array).permute(2,0,1).float()[None]/255.
    return image,labels,str(path)


def measure_joint(model,yaml_cfg,height=640,width=640):
    with torch.random.fork_rng(devices=[]):
        training_params={name:sum(p.numel() for p in getattr(model,name).parameters()) for name in ['enhancer','detector']}
        deployed=copy.deepcopy(model).cpu().eval();deployed.preview_dir=None;deployed.preview_count=0
        encoder=deployed.detector.encoder;decoder=deployed.detector.decoder
        encoder.eval_spatial_size=[height,width]
        for i in encoder.use_encoder_idx:
            stride=encoder.feat_strides[i]
            setattr(encoder,f'pos_embed{i}',encoder.build_2d_sincos_position_embedding(
                width//stride,height//stride,encoder.hidden_dim,encoder.pe_temperature))
        decoder.eval_spatial_size=[height,width];decoder.anchors,decoder.valid_mask=decoder._generate_anchors()
        deployed.detector.deploy()
        image,labels,path=profile_inputs(yaml_cfg,height,width)
        enhancer=_compute(deployed.enhancer,[image,labels])
        with torch.no_grad():enhanced=deployed.enhance(image,labels).clamp(0,1)
        detector=_compute(deployed.detector,[enhanced])
        joint=_compute(ProfileSAMForward(deployed),[image,labels])
        for name,report in [('enhancer',enhancer),('detector',detector)]:
            report['training_params']=training_params[name]
            report['deployed_params']=sum(p.numel() for p in getattr(deployed,name).parameters())
        joint['training_params']=sum(training_params.values())
        joint['deployed_params']=sum(p.numel() for p in deployed.parameters())
        assert joint['training_params']==sum(p.numel() for p in model.parameters())
        assert joint['deployed_params']==enhancer['deployed_params']+detector['deployed_params']
        gap=joint['budget_flops']-enhancer['budget_flops']-detector['budget_flops']
        assert abs(gap)<max(10000,joint['budget_flops']*1e-5),gap
        return dict(architecture='OURS6_NO_JOIN_1_DETECTOR_ACCUMULATION4',input_shape=[1,3,height,width],
            SAM_source_image=path,SAM_region_slots=int(labels.max())+1,enhancer=enhancer,detector=detector,joint=joint,
            parameters_exactly_additive=True,FLOPs_additivity_gap=gap,optimizer_step_policy='detector_accumulation_uie_batchwise', gradient_accumulation_steps=4,
            scope='one enhanced image followed by detection; excludes LSUI loss branch, VGG and backward; offline SAM maps supplied')


def format_report(report):
    lines=['','='*78,'[Ours_6_no_join_1 模型参数量与 FLOPs / SAMRegionEnhanceNet + N_5]',
        f"Input: {report['input_shape']}; SAM region slots: {report['SAM_region_slots']}"]
    for label,key in [('SAMRegionEnhanceNet','enhancer'),('N_5 detector','detector'),('Ours_6_no_join_1 full serial pipeline','joint')]:
        part=report[key]
        lines.append(f"{label}: training params={part['training_params']:,} ({part['training_params']/1e6:.6f} M), deploy params={part['deployed_params']:,} ({part['deployed_params']/1e6:.6f} M)")
        lines.append(f"  FLOPs={part['budget_flops']/1e9:.6f} G = calflops {part['calflops_flops']/1e9:.6f} G + conservative reserve {part['extra_conservative_ops']/1e9:.6f} G")
    lines+=['1 MAC = 2 FLOPs；完整串联推理；不计离线 SAM 分割、LSUI 损失/VGG、反向传播。',
        '检测梯度累积=4；增强每个实际 batch 更新一次。','='*78,'']
    return '\n'.join(lines)


def main():
    parser=argparse.ArgumentParser();parser.add_argument('-c','--config',required=True)
    parser.add_argument('--height',type=int,default=640);parser.add_argument('--width',type=int,default=640)
    parser.add_argument('--json-output');args=parser.parse_args()
    from D_FINE_N_UIE_Ours_6_no_join.train import build_parser,build_config
    training_args=build_parser().parse_args(['-c',args.config,'--preview-count','0'])
    cfg=build_config(training_args);report=measure_joint(cfg.model,cfg.yaml_cfg,args.height,args.width)
    print(format_report(report),flush=True)
    if args.json_output:
        path=Path(args.json_output);path.parent.mkdir(parents=True,exist_ok=True);path.write_text(json.dumps(report,indent=2))

if __name__=='__main__':main()
