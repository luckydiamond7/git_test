"""Read-only checkpoint sensitivity audit. Diagnostic interventions are NOT new trained ablations."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for data in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(data)
    return h.hexdigest()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for key in ('e0', 'e1', 'e2'):
        p.add_argument('--' + key, help='Actual trained JOINT checkpoint')
    p.add_argument('--dataset', choices=['DUO', 'UTDAC2020'], default='DUO')
    p.add_argument('--data-root', help='Default: project/data/dataset')
    p.add_argument('--weights', choices=['ema', 'model'], default='ema')
    p.add_argument('--samples', type=int, default=8)
    p.add_argument('--device', default='cuda:0')
    p.add_argument('--loss-probe', action='store_true', help='Also probe LSUI global/region gradient magnitudes; requires cached VGG')
    p.add_argument('--output', required=True)
    args = p.parse_args()
    if args.samples < 1 or not any((args.e0, args.e1, args.e2)):
        p.error('Provide at least one checkpoint and positive samples')
    if Path(args.output).exists():
        raise FileExistsError(args.output)

    import torch
    import numpy as np
    from PIL import Image
    from torch.nn import functional as F
    from src.core import YAMLConfig
    from D_FINE_N_UIE_Ours_6.components import JointUIEDetector
    from D_FINE_N_UIE_Ours_6.sam_region_enhance_net import SAMRegionEnhanceNet
    from D_FINE_N_UIE_Ours_6.region_data import load_region_labels
    from D_FINE_N_UIE_Ours_6.joint_solver import JOINT_ARCHITECTURE

    device = torch.device(args.device)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    data = Path(args.data_root) if args.data_root else ROOT / 'data' / args.dataset
    split = 'val' if args.dataset == 'DUO' else 'test'
    ann_name = 'instances_val_zero_based.json' if args.dataset == 'DUO' else 'instances_val2017_zero_based.json'
    annotation = data / 'annotations' / ann_name
    images = sorted(json.loads(annotation.read_text())['images'], key=lambda x: x['id'])[:args.samples]
    cfg = YAMLConfig(str(ROOT / 'D_FINE_N_UIE_Ours_6' / f'dfine_hgnetv2_n_{args.dataset.lower()}.yml'))
    cfg.yaml_cfg.setdefault('HGNetv2', {})['pretrained'] = False
    detector = cfg.model.to(device).float().eval()

    def difference(a, b):
        delta = (a - b).abs()
        return {'mean_abs': float(delta.mean()), 'max_abs': float(delta.max()),
                'rms': float(delta.square().mean().sqrt())}

    def state_hash(state):
        h = hashlib.sha256()
        for key, value in sorted(state.items()):
            value = value.detach().cpu().contiguous()
            h.update(f'{key}:{value.dtype}:{tuple(value.shape)}'.encode())
            h.update(value.reshape(-1).view(torch.uint8).numpy().tobytes())
        return h.hexdigest()

    report = {'scope': 'same-checkpoint mask interventions, NOT retraining and NOT COCO AP',
              'dataset': args.dataset, 'annotation_sha256': digest(annotation),
              'precision': 'FP32', 'weights': args.weights, 'records': [],
              'interpretation': 'No universal threshold implies AP gain; compare image, coefficient and prediction changes together.'}
    pair_probe = None
    if args.loss_probe:
        cache = Path(torch.hub.get_dir()) / 'checkpoints/vgg19_bn-c79401a0.pth'
        if not cache.is_file():
            raise FileNotFoundError(f'Cache VGG first; audit will not download weights: {cache}')
        from D_FINE_N_UIE_Ours_6.enhancement_data import RegionDataset
        from D_FINE_N_UIE_Ours_6.global_losses import CombinedLoss
        from D_FINE_N_UIE_Ours_6.sam_region_losses import RegionLoss
        lsui = ROOT / 'UIE_Net2/data/LSUI/train'
        paired = RegionDataset(lsui / 'input', lsui / 'target', lsui / 'input-regions', 256, augment=False)
        x, y, lab, name = paired[0]
        pair_probe = (x[None].to(device), y[None].to(device), lab[None].to(device), name,
                      CombinedLoss(device).to(device).eval(), RegionLoss().to(device))

    for experiment in ('E0', 'E1', 'E2'):
        path = getattr(args, experiment.lower())
        if not path:
            continue
        checkpoint = torch.load(path, map_location='cpu', weights_only=False)
        if checkpoint.get('architecture') != JOINT_ARCHITECTURE:
            raise ValueError('Expected a trained Ours_6-family joint checkpoint, not an initialization or enhancer-only file')
        if experiment != 'E2':
            meta = checkpoint.get('ablation', {})
            if meta.get('experiment') != experiment or meta.get('dataset') != args.dataset:
                raise ValueError(f'{experiment}: checkpoint identity mismatch: {meta}')
        elif checkpoint.get('ablation', {}).get('experiment', 'E2') != 'E2':
            raise ValueError('An E0/E1 checkpoint cannot be labeled E2')
        selected = checkpoint['model'] if args.weights == 'model' else checkpoint['ema']['module']
        selected = {k.removeprefix('module.'): v for k, v in selected.items()}
        if not checkpoint.get('sam_uie_config'):
            raise ValueError('Require a complete joint checkpoint with sam_uie_config')
        model = JointUIEDetector(SAMRegionEnhanceNet(checkpoint['sam_uie_config']['width']), detector,
                                 preview_count=0).to(device).float().eval()
        model.load_state_dict(selected, strict=True)
        ycfg = checkpoint.get('run_protocol', {}).get('config', {})
        record = {'experiment': experiment, 'checkpoint': str(Path(path).resolve()),
                  'checkpoint_sha256': digest(path), 'last_epoch': checkpoint.get('last_epoch'),
                  'best_metric': checkpoint.get('best_detection_metric'),
                  'identity': checkpoint.get('ablation'),
                  'initial_state_hash': checkpoint.get('ablation', {}).get('initial_state', {}).get('state_sha256'),
                  'accumulation': checkpoint.get('gradient_accumulation_steps', ycfg.get('gradient_accumulation_steps')),
                  'optimizer_step_policy': checkpoint.get('optimizer_step_policy'),
                  'uie_loss_config': checkpoint.get('uie_loss_config'),
                  'training_config': {k: ycfg.get(k) for k in ('train_dataloader', 'epochs', 'optimizer', 'lr_warmup_scheduler', 'use_amp', 'use_ema')},
                  'enhancer_sha256': state_hash(model.enhancer.state_dict()),
                  'detector_sha256': state_hash(model.detector.state_dict()), 'samples': []}
        record['parameter_probe'] = {k: {'abs_max': float(v.abs().max()),
                                        'nonzero_count': int(torch.count_nonzero(v))}
                                     for k, v in model.enhancer.state_dict().items()
                                     if k in ('region_mlp.2.weight', 'region_mlp.2.bias', 'head.weight', 'head.bias')}
        with torch.inference_mode():
            for item in images:
                rgb_path = data / 'images' / split / item['file_name']
                with Image.open(rgb_path) as image:
                    image = image.convert('RGB')
                    labels = load_region_labels(rgb_path, data / 'images' / (split + '-regions'))
                    if labels.shape != (image.height, image.width):
                        raise ValueError(f'Original RGB/SAM size mismatch: {rgb_path}')
                    array = np.array(image.resize((640, 640), Image.Resampling.BILINEAR), copy=True)
                x = torch.from_numpy(array).permute(2, 0, 1)[None].to(device).float() / 255
                real = F.interpolate(labels[None, None].float(), (640, 640), mode='nearest')[:, 0].long().to(device)
                single = torch.ones_like(real)
                shifted = real.roll(shifts=(213, 157), dims=(-2, -1))  # move boundaries, NOT renumber IDs
                captures = []
                hook = model.enhancer.region_mlp.register_forward_hook(lambda m, i, o: captures.append(o.tanh().detach()))
                try:
                    actual_real = model.enhance(x, real)
                finally:
                    hook.remove()
                actual_single = model.enhance(x, single)
                actual_shifted = model.enhance(x, shifted)
                hook = model.enhancer.region_mlp.register_forward_hook(lambda m, i, o: torch.zeros_like(o))
                try:
                    no_modulation = model.enhance(x, real)
                finally:
                    hook.remove()
                ids, counts = real.unique(return_counts=True)
                active = captures[0][0, :, ids]
                coeff_span = active.max(-1).values - active.min(-1).values
                outputs = {}
                for name, enhanced in [('real', actual_real), ('single', actual_single),
                                       ('shifted', actual_shifted), ('zero_modulation', no_modulation), ('raw_rgb', x)]:
                    result = model.detector(enhanced.clamp(0, 1))
                    outputs[name] = {k: result[k].detach().clone() for k in ('pred_logits', 'pred_boxes')}
                sample = {'image_id': item['id'], 'path': str(rgb_path), 'rgb_sha256': digest(rgb_path),
                          'resized_region_ids': ids.tolist(), 'positive_regions': int((ids > 0).sum()),
                          'background_fraction': float((real == 0).float().mean()),
                          'largest_region_fraction': float(counts.max() / real.numel()),
                          'coeff_span_mean_by_group': {k: float(v.mean()) for k, v in zip(
                              ('gamma', 'beta', 'gain', 'bias'), coeff_span.split([model.enhancer.width, model.enhancer.width, 3, 3]))},
                          'coeff_tanh_saturation_fraction': float((active.abs() > .99).float().mean()),
                          'out_of_range_fraction': float(((actual_real < 0) | (actual_real > 1)).float().mean()),
                          'enhancement_real_vs_raw': difference(actual_real, x),
                          'interventions': {}}
                for name, enhanced in [('single', actual_single), ('shifted', actual_shifted), ('zero_modulation', no_modulation)]:
                    sample['interventions'][name] = {
                        'RGB_before_clamp': difference(actual_real, enhanced),
                        'RGB_after_clamp': difference(actual_real.clamp(0, 1), enhanced.clamp(0, 1)),
                        'prediction': {key: difference(outputs['real'][key], outputs[name][key]) for key in outputs['real']}}
                sample['raw_RGB_prediction_difference'] = {key: difference(outputs['real'][key], outputs['raw_rgb'][key]) for key in outputs['real']}
                sample['note'] = 'Query-wise prediction differences are sensitivity probes, not matched-object AP changes. For E0, single is its actual inference policy.'
                record['samples'].append(sample)
                print(experiment, item['id'], 'real-vs-single RGB MAE:', sample['interventions']['single']['RGB_after_clamp']['mean_abs'], flush=True)
        if pair_probe is not None:
            x, target, labels, name, global_loss, regional_loss = pair_probe
            used_labels = torch.ones_like(labels) if experiment == 'E0' else labels
            prediction = model.enhance(x, used_labels)
            _, mse, vgg, structural = global_loss(prediction, target)
            conf = checkpoint.get('uie_loss_config', {})
            vgg_weight = conf.get('vgg_weight', 1.)
            global_objective = mse + structural + vgg_weight * vgg
            region = regional_loss(prediction, target, labels)[0]
            epoch = checkpoint.get('best_detection_metric', {}).get('epoch', checkpoint.get('last_epoch', 9))
            # Counterfactual for E0/E1; never describe this as their training objective.
            maximum = conf.get('region_weight', .2) if experiment == 'E2' else .2
            weight = maximum * min(1., (epoch + 1) / 10.)
            parameters = list(model.enhancer.parameters())
            def grad_vector(loss, retain):
                gradients = torch.autograd.grad(loss, parameters, retain_graph=retain, allow_unused=True)
                return torch.cat([(torch.zeros_like(p) if g is None else g).flatten() for p, g in zip(parameters, gradients)])
            g_global = grad_vector(global_objective, True)
            g_region = grad_vector(weight * region, False)
            record['LSUI_loss_probe'] = {'sample': name, 'global': float(global_objective.detach()),
                'region_unweighted': float(region.detach()), 'region_weight_used': weight,
                'global_grad_norm': float(g_global.norm()), 'weighted_region_grad_norm': float(g_region.norm()),
                'region_to_global_grad_norm': float(g_region.norm() / g_global.norm().clamp_min(1e-12)),
                'gradient_cosine': float(torch.nn.functional.cosine_similarity(g_global[None], g_region[None])),
                'note': 'One LSUI sample only, excludes detection gradient. E0/E1 regional gradient is counterfactual; missing E2 loss settings use explicit defaults.'}
        report['records'].append(record)
        del model, checkpoint, selected
    report['identical_component_hashes'] = [
        {'pair': [a['experiment'], b['experiment']],
         'enhancer_identical': a['enhancer_sha256'] == b['enhancer_sha256'],
         'detector_identical': a['detector_sha256'] == b['detector_sha256']}
        for i, a in enumerate(report['records']) for b in report['records'][i + 1:]]
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding='utf-8')
    print(f'Saved diagnostic evidence: {output}', flush=True)


if __name__ == '__main__':
    main()
