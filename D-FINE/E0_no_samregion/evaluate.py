"""One checkpoint, one dataset, common accuracy/complexity/latency definitions."""
import argparse
import copy
import importlib.metadata
import json
from pathlib import Path
import statistics
import sys
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import torch
import torchvision
from E0_no_samregion.train_joint import parser as training_parser, build_config
from E0_no_samregion.protocol import validate_identity, sha256, write_json
from D_FINE_N_UIE_Ours_6.joint_solver import JOINT_ARCHITECTURE, DETECTOR_ARCHITECTURE

METRICS = ['mAP', 'mAP50', 'mAP75', 'AP-S', 'AP-M', 'AP-L', 'Params', 'FLOPs', 'Latency', 'FPS']


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--experiment', choices=['E0', 'E1', 'E2'], required=True)
    p.add_argument('--dataset', choices=['DUO', 'UTDAC2020'], required=True)
    p.add_argument('--checkpoint', required=True)
    p.add_argument('--config')
    p.add_argument('--mode', choices=['all', 'accuracy', 'params', 'flops', 'speed'], default='all')
    p.add_argument('--weights', choices=['ema', 'model'], default='ema')
    p.add_argument('--device', default='cuda:0')
    p.add_argument('--samples', type=int, default=16)
    p.add_argument('--sample-ids', help='JSON list of COCO image IDs, in fixed order')
    p.add_argument('--warmup', type=int, default=50)
    p.add_argument('--iterations', type=int, default=300)
    p.add_argument('--e2-evidence', help='Historical mapping JSON; missing evidence means reference only')
    p.add_argument('--output')
    p.add_argument('-u', '--update', nargs='+')
    return p


@torch.inference_mode()
def run(args):
    if min(args.samples, args.iterations) < 1 or args.warmup < 0:
        raise ValueError('Invalid sample or timing count')
    if args.output and Path(args.output).exists():
        raise FileExistsError(args.output)
    checkpoint = torch.load(args.checkpoint, map_location='cpu', weights_only=False)
    digest = sha256(args.checkpoint)
    evidence = None
    if args.experiment != 'E2':
        validate_identity(checkpoint, args.experiment, args.dataset)
    else:
        if checkpoint.get('architecture') != JOINT_ARCHITECTURE or checkpoint.get('detector_architecture') != DETECTOR_ARCHITECTURE:
            raise ValueError('E2 requires an original complete Ours_6 checkpoint')
        if args.e2_evidence:
            evidence = json.loads(Path(args.e2_evidence).read_text(encoding='utf-8-sig'))
            if evidence.get('dataset') != args.dataset or evidence.get('checkpoint_sha256') != digest:
                raise ValueError('Historical E2 dataset/hash mapping mismatch')
        else:
            raise ValueError('Supply --e2-evidence binding this historical checkpoint hash to its dataset; unknown protocol fields may remain pending')
    config = args.config
    if args.experiment == 'E2' and not config:
        config = str(ROOT / 'D_FINE_N_UIE_Ours_6' / f'dfine_hgnetv2_n_{args.dataset.lower()}.yml')
    argv = ['--dataset', args.dataset]
    if config:
        argv += ['-c', config]
    t = training_parser(args.experiment).parse_args(argv)
    t.device, t.update, t.preview_count = args.device, args.update, 0
    cfg = build_config(t, checkpoint)
    settings = {k: cfg.yaml_cfg[k] for k in checkpoint['detector_settings']}
    if settings != checkpoint['detector_settings']:
        raise ValueError('Checkpoint detector settings disagree with evaluation config')
    state = checkpoint['model'] if args.weights == 'model' else checkpoint['ema']['module']
    model = cfg.model
    model.load_state_dict(state, strict=True)
    model.preview_dir, model.preview_count = None, 0
    device = torch.device(args.device)
    if device.type == 'cuda':
        torch.cuda.set_device(device)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    model = model.to(device).float().eval()
    postprocessor = cfg.postprocessor.to(device).eval()
    report = {'schema': 1, 'experiment': args.experiment, 'dataset': args.dataset,
              'checkpoint': str(Path(args.checkpoint).resolve()), 'checkpoint_sha256': digest,
              'weights': args.weights, 'mode': args.mode,
              'metrics': {k: '未测' for k in METRICS},
              'ablation': checkpoint.get('ablation'), 'historical_evidence': evidence,
              'comparison_qualification': 'reference_pending_protocol_audit',
              'conditions': {'torch': torch.__version__, 'torchvision': torchvision.__version__,
                             'cuda': torch.version.cuda, 'device': str(device),
                             'gpu': torch.cuda.get_device_name(device) if device.type == 'cuda' else None,
                             'precision': 'FP32', 'tf32': False, 'graph': 'eval_unfused',
                             'inference_mode': True, 'input': [1, 3, 640, 640],
                             'scope': 'GPU inputs -> enhancement -> detector -> postprocessor',
                             'regions': 'preloaded before timing; E0 also creates ones inside forward',
                             'selection_rule': checkpoint.get('best_detection_metric', '未核实')},
              'resolved_config': cfg.yaml_cfg}
    if args.mode in ('all', 'params'):
        counts = {name: sum(p.numel() for p in getattr(model, name).parameters())
                  for name in ('enhancer', 'detector')}
        counts['total'] = sum(p.numel() for p in model.parameters())
        report['parameters'] = counts
        report['metrics']['Params'] = counts['total'] / 1e6
    if args.mode == 'params':
        return report
    # Evaluation uses the same validation transforms and original COCO GT areas.
    cfg.yaml_cfg['val_dataloader']['total_batch_size'] = 1
    cfg.yaml_cfg['val_dataloader']['num_workers'] = 0
    loader = cfg.val_dataloader
    report['data'] = {'annotation': loader.dataset.ann_file,
                      'annotation_sha256': sha256(loader.dataset.ann_file),
                      'images': loader.dataset.img_folder, 'count': len(loader.dataset)}
    if args.mode in ('all', 'accuracy'):
        evaluator = cfg.evaluator
        evaluator.cleanup()
        for samples, targets in loader:
            samples = samples.to(device)
            labels = torch.stack([x['sam_labels'] for x in targets]).to(device)
            sizes = torch.stack([x['orig_size'] for x in targets]).to(device)
            results = postprocessor(model(samples, sam_labels=labels), sizes)
            evaluator.update({int(t['image_id'].item()): result for t, result in zip(targets, results)})
        evaluator.synchronize_between_processes()
        evaluator.accumulate()
        evaluator.summarize()
        result = evaluator.coco_eval['bbox']
        for name, value in zip(METRICS[:6], result.stats[:6]):
            report['metrics'][name] = float(value) * 100 if value >= 0 else 'N/A'
        report['coco'] = {'maxDets': result.params.maxDets, 'areaRng': result.params.areaRng,
                          'iouThrs': result.params.iouThrs.tolist(), 'useCats': result.params.useCats,
                          'category_ids': list(result.params.catIds)}
    if args.mode in ('all', 'speed', 'flops'):
        ids = (json.loads(Path(args.sample_ids).read_text()) if args.sample_ids
               else loader.dataset.ids[:args.samples])
        if not ids or len(set(ids)) != len(ids):
            raise ValueError('Require a nonempty unique sample list')
        index = {int(image_id): i for i, image_id in enumerate(loader.dataset.ids)}
        prepared, sample_records = [], []
        for image_id in ids:
            images, targets = loader.collate_fn([loader.dataset[index[image_id]]])
            if images.shape != (1, 3, 640, 640):
                raise ValueError(f'Benchmark input must be 1x3x640x640, got {images.shape}')
            labels = torch.stack([target['sam_labels'] for target in targets])
            sizes = torch.stack([target['orig_size'] for target in targets])
            prepared.append((images.to(device), labels.to(device), sizes.to(device)))
            sample_records.append({'image_id': image_id, 'path': targets[0]['image_path'],
                                   'region_slots': int(labels.max()) + 1,
                                   'valid_regions': int((labels.unique() > 0).sum())})
        report['samples'] = sample_records
        if args.mode in ('all', 'flops'):
            try:
                from D_FINE_N_UIE_Ours_6.profile_model import _compute, ProfileSAMForward
                # Profile a copy; profiling hooks must not alter the timed model.
                measured = copy.deepcopy(model)
                parts = [_compute(ProfileSAMForward(measured), [im, lab]) for im, lab, _ in prepared]
                report['flops'] = {'tool': 'calflops', 'version': importlib.metadata.version('calflops'),
                                   'per_sample': parts, 'aggregation': 'arithmetic mean',
                                   'multiply_add': '1 MAC = 2 FLOPs',
                                   'scope': 'enhancer + detector, excludes postprocessor',
                                   'status': 'estimate_with_historical_empirical_reserve',
                                   'coverage': 'Native calflops plus Ours_6 reserves for scatter/gather, statistics, '
                                               'gating, interpolation, scale selection and deformable attention; '
                                               'Top-K/comparison costs and possible double counting are not exact.'}
                report['metrics']['FLOPs'] = statistics.mean(p['budget_flops'] for p in parts) / 1e9
            except (ImportError, RuntimeError, NotImplementedError) as exc:
                report['metrics']['FLOPs'] = 'N/A'
                report['flops'] = {'reason': str(exc), 'status': 'no_interpretable_measurement'}
        if args.mode in ('all', 'speed'):
            if device.type != 'cuda' or '3090' not in torch.cuda.get_device_name(device):
                raise ValueError('Main-table speed requires the specified NVIDIA RTX 3090')
            def forward(item):
                image, labels, sizes = item
                return postprocessor(model(image, sam_labels=labels), sizes)
            for i in range(args.warmup):
                forward(prepared[i % len(prepared)])
            torch.cuda.synchronize(device)
            times = []
            for i in range(args.iterations):
                start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                start.record()
                forward(prepared[i % len(prepared)])
                end.record()
                end.synchronize()
                times.append(start.elapsed_time(end))
            latency = statistics.mean(times)
            report['metrics'].update(Latency=latency, FPS=1000 / latency)
            report['timing'] = {'warmup': args.warmup, 'iterations': args.iterations, 'milliseconds': times,
                                'serial_order': 'fixed samples cycled by index'}
    return report


def main():
    args = parser().parse_args()
    report = run(args)
    if args.output:
        write_json(args.output, report)
    print(json.dumps(report, ensure_ascii=False, indent=2, default=str))


if __name__ == '__main__':
    main()
