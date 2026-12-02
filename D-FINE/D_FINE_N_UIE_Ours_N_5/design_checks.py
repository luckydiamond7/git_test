"""Numerical tests for new compression, scale alignment, and MAL supervision."""
import sys,json,copy
from pathlib import Path
import torch
from torch.nn import functional as F
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from src.core import YAMLConfig
from D_FINE_N_UIE_Ours_N_5 import model
from D_FINE_N_UIE_Ours_N_5.low_rank import factorize
from D_FINE_N_UIE_Ours_N_5.scale_selection import SpatialScaleSelection
from D_FINE_N_UIE_Ours_N_5.solver import N5DetSolver
from D_FINE_N_UIE_Ours_N_5.native_solver import tail_lr_factor

def main():
    torch.set_num_threads(4);torch.manual_seed(7)
    weight=torch.randn(24,40,1,1);scale=torch.randn(24)
    a,b,energy=factorize(weight,scale,24)
    assert torch.allclose(b.flatten(1)@a.flatten(1),weight.flatten(1),atol=1e-5)
    assert energy>.99999
    module=SpatialScaleSelection(64);x=[torch.randn(2,64,8,8) for _ in range(3)]
    assert torch.count_nonzero(module(x))==0
    with torch.no_grad():module.gain.fill_(.2)
    expected=module.gain.tanh()*module.mix(torch.stack(x).mean(0))
    assert torch.allclose(module(x),expected,atol=1e-6)
    cfg=YAMLConfig(str(Path(__file__).with_name('config.yml')))
    criterion=cfg.criterion;criterion._mal_factor=1.
    logits=torch.randn(1,4,4,requires_grad=True);boxes=torch.tensor([[[.5,.5,.2,.2]]*4])
    targets=[dict(boxes=torch.tensor([[.5,.5,.2,.2]]),labels=torch.tensor([2]))]
    indices=[(torch.tensor([1]),torch.tensor([0]))]
    out=dict(pred_boxes=boxes,pred_logits=logits)
    loss=criterion.loss_labels_vfl(out,targets,indices,1.)['loss_vfl']
    target=torch.zeros_like(logits);target[0,1,2]=1.
    weights=logits.detach().sigmoid().square()*(1-target)+target
    expected=F.binary_cross_entropy_with_logits(logits,target,weight=weights,reduction='sum')
    assert torch.allclose(loss,expected)
    loss.backward();assert logits.grad[0,1,2]<0 and logits.grad[0,0,0]>0
    empty=[dict(boxes=torch.empty(0,4),labels=torch.empty(0,dtype=torch.long))]
    idx=[(torch.empty(0,dtype=torch.long),torch.empty(0,dtype=torch.long))]
    assert torch.isfinite(criterion.loss_labels_vfl(out,empty,idx,1.)['loss_vfl'])
    solver=N5DetSolver(cfg)
    for path in ['output/D_FINE_N_Baseline_DUO_small/best_stg1.pth','output/D_FINE_N_UIE_Ours_N_4/best_stg1.pth']:
        try:solver.load_tuning_state(str(ROOT/path));raise AssertionError('Improved detector accepted')
        except ValueError:pass
    try:solver.load_state_dict({'architecture':'HF_CALIBRATED_COMPACT_P4_P5_FFN_N5_COCO','gradient_accumulation_steps':4});raise AssertionError('Old architecture accepted')
    except ValueError:pass
    solver.last_epoch=-1;solver.best_global=.6;solver.best_stages={'stage1':.6};solver.stage2_base_lrs=[.0001,.0002]
    state=solver.state_dict();other=N5DetSolver(cfg);other.load_state_dict(state)
    assert other.best_global==.6 and other.best_stages==solver.best_stages and other.stage2_base_lrs==solver.stage2_base_lrs
    assert tail_lr_factor(89,90,100,.1)==1. and abs(tail_lr_factor(99,90,100,.1)-.1)<1e-10
    result={'checks_passed':True,'full_rank_SVD_reconstruction':True,'spatial_scale_group_alignment':True,'zero_residual_initialization':True,
        'MAL_formula_and_empty_targets':True,'MAL_gradient_signs':True,'trained_detector_initialization_rejected':True,
        'old_N5_rejected':True,'resume_best_and_LR_state_restored':True}
    p=ROOT/'logs/D_FINE_N_UIE_Ours_N_5/design_checks.json';p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(result,indent=2));print(result)

if __name__=='__main__':main()
