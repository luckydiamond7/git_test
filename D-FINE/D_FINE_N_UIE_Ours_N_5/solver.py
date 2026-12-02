"""N5-local solver, initialization and checkpoint protocol."""
from pathlib import Path
import torch
from src.misc import dist_utils
from .native_solver import DetSolver
from .weight_transfer import load_coco_weights
from .model import ARCHITECTURE

class N5DetSolver(DetSolver):
    def load_tuning_state(self,path):
        original=Path(__file__).resolve().parents[1]/'weights/dfine_n_coco.pth'
        if Path(path).resolve()!=original.resolve():
            raise ValueError('Initialize only from weights/dfine_n_coco.pth')
        checkpoint=torch.load(path,map_location='cpu')
        model=dist_utils.de_parallel(self.model)
        self.transfer_report=load_coco_weights(model,checkpoint)
        from .initialization import initialize_subspaces
        report=initialize_subspaces(model,checkpoint,self.cfg.yaml_cfg['train_dataloader']['dataset']['img_folder'],
                                    **self.cfg.yaml_cfg['subspace_initialization'])
        self.transfer_report['subspace_initialization']=report
        logdir=Path(self.cfg.yaml_cfg['metrics_dir']);logdir.mkdir(parents=True,exist_ok=True)
        import json
        (logdir/'initialization.json').write_text(json.dumps(report,indent=2))
    def experiment_settings(self):
        y=self.cfg.yaml_cfg
        c=y['N5Criterion']
        return {'criterion':y['criterion'],'subspace_initialization':dict(y['subspace_initialization']),
                **{k:c[k] for k in ['outer_ratio','iou_ratio','nwd_constant','hf_mix','hf_warmup_epochs','fine_objectness_weight','mal_warmup_epochs']},
                'backbone':dict(y['N5Backbone']), 'encoder':dict(y['N5Encoder']),
                'decoder':dict(y['N5Decoder']), 'strides':[8,16,32],
                'hidden_dim':128,'num_layers':3,'num_points':[3,6,6],
                'dim_feedforward':512,'query_selection':'200_coarse_100_fine',
                'proposal_projection':'original_full_rank_on_foreground_shortlist',
                'backbone_protocol':'full_nonlinear_widths_BN_weighted_SVD',
                'bridge_protocol':'phase_packed_P2_CAF64_zero_residual_spatial_scale_selection',
                'stage2_final_lr_ratio':y['stage2_final_lr_ratio']}
    def load_state_dict(self,state):
        if state.get('architecture')!=ARCHITECTURE or state.get('gradient_accumulation_steps')!=4:
            raise ValueError('Resume/test requires an N5 checkpoint with accumulation=4')
        if state.get('experiment_settings')!=self.experiment_settings():
            raise ValueError('Resume/test requires matching HF architecture and loss settings')
        super().load_state_dict(state)
        self.transfer_report=state.get('weight_transfer_report')
        for key in ['best_global','best_stages','stage2_base_lrs']:
            if key in state:setattr(self,key,state[key])
    def state_dict(self):
        state=super().state_dict()
        state.update(architecture=ARCHITECTURE,gradient_accumulation_steps=4,
                     experiment_settings=self.experiment_settings(),
                     initialization_protocol='original_COCO_only_no_teacher',
                     weight_transfer_report=getattr(self,'transfer_report',None),
                     best_global=getattr(self,'best_global',-1.),best_stages=getattr(self,'best_stages',{}),
                     stage2_base_lrs=getattr(self,'stage2_base_lrs',None))
        return state
    def fit(self):
        if self.cfg.yaml_cfg.get('gradient_accumulation_steps')!=4:
            raise ValueError('N5 requires gradient_accumulation_steps=4')
        return super().fit()
