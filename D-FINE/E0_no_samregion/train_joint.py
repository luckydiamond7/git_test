"""Training and complete, shared initialization for E0/E1."""
import argparse
import json
from pathlib import Path
import random
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import torch
from torch.utils.data import DataLoader
from D_FINE_N_UIE_Ours_6.train_joint import build_parser as original_parser
from D_FINE_N_UIE_Ours_6.components import build_sam_uie_from_checkpoint
from D_FINE_N_UIE_Ours_6.sam_region_enhance_net import SAMRegionEnhanceNet
from E0_no_samregion.solver import AccumulationSolver
from E0_no_samregion.accumulation import validate_steps
from src.core import YAMLConfig, yaml_utils
from src.solver._solver import BaseSolver
from src.misc import dist_utils
from E0_no_samregion.components import AblationDetector, GlobalOnlyLoss
from E0_no_samregion.data import GlobalPairDataset, StrictRegionDataset, global_pair_collate
from E0_no_samregion.protocol import DIRECTORIES, identity, validate_identity, sha256, source_manifest, write_json


def rng_state():
    return {'python': random.getstate(), 'numpy': np.random.get_state(),
            'torch': torch.get_rng_state(),
            'cuda': torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None}


def restore_rng(state):
    random.setstate(state['python'])
    np.random.set_state(state['numpy'])
    torch.set_rng_state(state['torch'])
    if state['cuda'] is not None and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(state['cuda'])


def state_hash(state):
    import hashlib
    h = hashlib.sha256()
    for name, tensor in sorted(state.items()):
        tensor = tensor.detach().cpu().contiguous()
        h.update(f'{name}:{tensor.dtype}:{tuple(tensor.shape)}'.encode())
        h.update(tensor.reshape(-1).view(torch.uint8).numpy().tobytes())
    return h.hexdigest()


def remap_paths(value):
    if isinstance(value, dict):
        return {k: remap_paths(v) for k, v in value.items()}
    if isinstance(value, list):
        return [remap_paths(v) for v in value]
    if isinstance(value, str):
        return value.replace('/root/sqwu/D-FINE', str(ROOT))
    return value


def build_config(args, checkpoint=None):
    path = args.config or str(ROOT / DIRECTORIES[args.experiment] / f'config_{args.dataset.lower()}.yml')
    updates = yaml_utils.parse_cli(args.update)
    for key in ('device', 'seed', 'use_amp', 'output_dir', 'summary_dir'):
        if getattr(args, key) is not None:
            updates[key] = getattr(args, key)
    cfg = YAMLConfig(path, **updates)
    cfg.yaml_cfg = remap_paths(cfg.yaml_cfg)
    y = cfg.yaml_cfg
    if args.experiment != 'E2' and (y.get('ablation_dataset') != args.dataset or
                                  y.get('ablation_experiment') != args.experiment):
        raise ValueError('Config experiment/dataset identity disagrees with CLI')
    y['use_wandb'] = False
    y['resume'], y['tuning'] = args.resume, args.tuning
    y.setdefault('HGNetv2', {})['pretrained'] = False
    validate_steps(y.get('gradient_accumulation_steps', 1))
    if args.experiment == 'E0':
        for key in ('train_dataloader', 'val_dataloader'):
            y[key]['dataset']['type'] = 'CocoDetection'
            y[key]['dataset'].pop('region_dir', None)
            y[key]['collate_fn']['type'] = 'E0BatchImageCollateFunction'
    else:
        for key in ('train_dataloader', 'val_dataloader'):
            y[key]['dataset']['type'] = 'AblationSAMCocoDetection'
    for key in list(cfg.__dict__):
        if not key.startswith('_') and key in y:
            setattr(cfg, key, y[key])
    detector = cfg.model
    if checkpoint is not None:
        enhancer = SAMRegionEnhanceNet(width=checkpoint['sam_uie_config']['width'])
    else:
        enhancer = build_sam_uie_from_checkpoint(args.uie_pretrained_checkpoint)
    cfg._model = AblationDetector(enhancer, detector, args.experiment,
                                 preview_dir=Path(cfg.output_dir) / 'enhanced_previews',
                                 train_preview_interval=args.save_enhanced_every,
                                 preview_count=args.preview_count)
    y['optimizer'].setdefault('params', []).insert(0, {
        'params': r'^enhancer\.', 'lr': args.uie_lr,
        'weight_decay': args.uie_weight_decay, 'joint_uie': True})
    return cfg


class AblationSolver(AccumulationSolver):
    def load_tuning_state(self, path):
        if self.joint_args.prepare_initial_state:
            return super().load_tuning_state(path)
        initial = torch.load(self.joint_args.initial_state, map_location='cpu', weights_only=False)
        expected = {'kind': 'complete_initial_state', 'dataset': self.joint_args.dataset,
                    'seed': self.joint_args.seed, 'detector_settings': self.detector_settings()}
        for key, value in expected.items():
            if initial.get(key) != value:
                raise ValueError(f'Initial state {key} mismatch')
        if initial['state_sha256'] != state_hash(initial['model']):
            raise ValueError('Initial state tensor hash mismatch')
        if initial['sources']['code'] != source_manifest(ROOT):
            raise ValueError('Source changed after preparing initialization; audit and prepare a new state')
        for entry in initial['sources']['initialization_images']:
            if sha256(entry['path']) != entry['sha256']:
                raise ValueError(f'Initialization image changed: {entry["path"]}')
        self._joint_module(self.model).load_state_dict(initial['model'], strict=True)
        self.detector_transfer_report = initial['detector_transfer_report']
        self.initial_record = {k: initial[k] for k in ('state_sha256', 'dataset', 'seed', 'sources')}
        self.initial_record['file_sha256'] = sha256(self.joint_args.initial_state)
        self.initial_record['path'] = str(Path(self.joint_args.initial_state).resolve())
        self._initial_rng = initial['rng']

    def state_dict(self):
        state = super().state_dict()
        state['ablation'] = {**identity(self.joint_args.experiment, self.joint_args.dataset),
                             'seed': self.joint_args.seed, 'initial_state': self.initial_record}
        state['run_protocol'] = self.run_protocol()
        state['rng'] = rng_state()
        return state

    def run_protocol(self):
        args = self.joint_args
        return {'config': self.cfg.yaml_cfg,
                'joint_args': {k: v for k, v in vars(args).items()
                               if k.startswith('uie_')},
                'seed': args.seed, 'sources': source_manifest(ROOT)}

    def load_state_dict(self, state):
        meta = validate_identity(state, self.joint_args.experiment, self.joint_args.dataset)
        if meta['seed'] != self.joint_args.seed:
            raise ValueError('Resume seed mismatch')
        saved = state['run_protocol']
        current = self.run_protocol()
        for key in ('joint_args', 'sources'):
            if saved[key] != current[key]:
                raise ValueError(f'Resume {key} mismatch; do not silently change the protocol')
        for key in ('optimizer', 'train_dataloader', 'val_dataloader', 'epochs', 'use_amp',
                    'use_ema', 'lr_scheduler', 'lr_warmup_scheduler', 'clip_max_norm',
                    'gradient_accumulation_steps'):
            if saved['config'].get(key) != current['config'].get(key):
                raise ValueError(f'Resume configuration mismatch: {key}')
        super().load_state_dict(state)
        self.initial_record = meta['initial_state']
        self._resume_rng = state.get('rng')

    def load_resume_state(self, path):
        self.load_state_dict(torch.load(path, map_location='cpu', weights_only=False))
        if self._resume_rng:
            restore_rng(self._resume_rng)

    def _save_best(self, stage, epoch, metric, evaluated_module):
        super()._save_best(stage, epoch, metric, evaluated_module)
        path = self.output_dir / f'best_{stage}_uie.pth'
        state = torch.load(path, map_location='cpu', weights_only=False)
        state['ablation'] = {**identity(self.joint_args.experiment, self.joint_args.dataset),
                             'seed': self.joint_args.seed, 'initial_state': self.initial_record,
                             'artifact_kind': 'enhancer_only'}
        torch.save(state, path)

    def train(self):
        # Skip historical factory: it unconditionally reads SAM and builds region loss.
        BaseSolver.train(self)
        args = self.joint_args
        if args.experiment == 'E0':
            dataset = GlobalPairDataset(args.uie_train_input, args.uie_train_target, args.uie_resize)
            collate = global_pair_collate
        else:
            dataset = StrictRegionDataset(args.uie_train_input, args.uie_train_target,
                                          args.uie_train_regions, args.uie_resize, augment=False)
            collate = None
        self.uie_loader = DataLoader(dataset, batch_size=args.uie_batch_size, shuffle=True,
                                     num_workers=args.uie_num_workers, pin_memory=torch.cuda.is_available(),
                                     drop_last=False, collate_fn=collate)
        self.uie_criterion = GlobalOnlyLoss(self.device, args.uie_vgg_weight).to(self.device)
        groups = [g for g in self.optimizer.param_groups if g.get('joint_uie')]
        expected = {id(p) for p in self._joint_module(self.model).enhancer.parameters() if p.requires_grad}
        actual = {id(p) for g in groups for p in g['params']}
        if len(groups) != 1 or actual != expected:
            raise RuntimeError('Enhancer optimizer coverage mismatch')
        if args.resume and self._resume_rng:
            restore_rng(self._resume_rng)
        elif not args.resume:
            # Assert the full pre-step state after setup and copy it for audit.
            module = self._joint_module(self.model)
            if state_hash(module.state_dict()) != self.initial_record['state_sha256']:
                raise RuntimeError('Model changed between initialization and first optimizer update')
            restore_rng(self._initial_rng)
            torch.save({'model': module.state_dict(), 'ablation': identity(args.experiment, args.dataset),
                        'initial_state': self.initial_record}, self.output_dir / 'initial_model.pth')
        write_json(self.output_dir / 'run_protocol.json', self.run_protocol())
        print(json.dumps(identity(args.experiment, args.dataset)), flush=True)
        print('loss_uie = global only; loss_detection + lambda_uie * loss_uie = loss_joint', flush=True)
        batch = self.cfg.yaml_cfg['train_dataloader']['total_batch_size']
        print(f'Physical detection batch={batch}, accumulation={self.accumulation_steps}, '
              f'nominal detection images/update={batch * self.accumulation_steps}; '
              'partial final windows contain fewer images', flush=True)


def parser(experiment='E0'):
    p = original_parser()
    for action in p._actions:
        if action.dest == 'config':
            action.required = False
    p.description = 'E0/E1 joint enhancement ablation'
    p.add_argument('--dataset', choices=['DUO', 'UTDAC2020'], required=True)
    p.add_argument('--initial-state', help='Shared full state produced by --prepare-initial-state')
    p.add_argument('--prepare-initial-state', metavar='PATH')
    p.set_defaults(experiment=experiment, seed=0, uie_region_weight=0.,
                   uie_pretrained_checkpoint=str(ROOT / 'UIE_Net2/outputs/SAMRegionEnhanceNet/best_psnr.pth'),
                   uie_train_input=str(ROOT / 'UIE_Net2/data/LSUI/train/input'),
                   uie_train_target=str(ROOT / 'UIE_Net2/data/LSUI/train/target'),
                   uie_train_regions=str(ROOT / 'UIE_Net2/data/LSUI/train/input-regions'))
    return p


def main(experiment='E0'):
    args = parser(experiment).parse_args()
    if args.test_only:
        raise ValueError('Use evaluate.py for checkpoint-only evaluation')
    if args.uie_region_weight != 0 or args.uie_vgg_weight < 0:
        raise ValueError('E0/E1 require zero region weight and nonnegative VGG weight')
    if args.resume and (args.initial_state or args.prepare_initial_state or args.tuning):
        raise ValueError('Resume is exclusive with initialization')
    if args.initial_state and args.prepare_initial_state:
        raise ValueError('Preparing and loading initialization are mutually exclusive')
    if not args.resume and not (args.initial_state or args.prepare_initial_state):
        raise ValueError('Provide a shared --initial-state, or prepare one first')
    if args.prepare_initial_state and Path(args.prepare_initial_state).exists():
        raise FileExistsError(args.prepare_initial_state)
    if not args.resume:
        args.tuning = args.tuning or str(ROOT / 'weights/dfine_n_coco.pth')
        if Path(args.tuning).resolve() != (ROOT / 'weights/dfine_n_coco.pth').resolve():
            raise ValueError('Only the shared COCO detector checkpoint is allowed')
    dist_utils.setup_distributed(args.print_rank, args.print_method, seed=args.seed)
    if dist_utils.get_world_size() != 1:
        raise ValueError('Initial implementation requires one GPU to preserve physical batch protocol')
    checkpoint = None
    if args.resume:
        checkpoint = torch.load(args.resume, map_location='cpu', weights_only=False)
        validate_identity(checkpoint, experiment, args.dataset)
    elif args.initial_state:
        checkpoint = torch.load(args.initial_state, map_location='cpu', weights_only=False)
    cfg = build_config(args, checkpoint)
    solver = AblationSolver(cfg, args)
    if args.prepare_initial_state:
        solver.model = cfg.model
        solver.load_tuning_state(args.tuning)
        sources = {'detector': {'path': args.tuning, 'sha256': sha256(args.tuning)},
                   'enhancer': {'path': args.uie_pretrained_checkpoint,
                                'sha256': sha256(args.uie_pretrained_checkpoint)},
                   'code': source_manifest(ROOT)}
        subspaces = solver.detector_transfer_report['subspace_initialization']
        sources['initialization_images'] = [
            {'path': str(Path(subspaces['image_folder']) / name),
             'sha256': sha256(Path(subspaces['image_folder']) / name)}
            for name in subspaces['fit_names'] + subspaces['check_names']]
        state = {'kind': 'complete_initial_state', 'dataset': args.dataset, 'seed': args.seed,
                 'model': cfg.model.state_dict(), 'sam_uie_config': cfg.model.enhancer.model_config(),
                 'detector_settings': solver.detector_settings(),
                 'detector_transfer_report': solver.detector_transfer_report,
                 'sources': sources, 'rng': rng_state()}
        state['state_sha256'] = state_hash(state['model'])
        path = Path(args.prepare_initial_state)
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(state, path)
        write_json(path.with_suffix('.json'), {k: v for k, v in state.items() if k not in ('model', 'rng')})
        print(f'Saved full initialization: {path}, tensors SHA256={state["state_sha256"]}')
    else:
        output = Path(cfg.output_dir)
        if not args.resume and (output / 'last.pth').exists():
            raise FileExistsError(f'{output}/last.pth exists; resume or choose a new output directory')
        solver.fit()
    dist_utils.cleanup()


if __name__ == '__main__':
    main()
