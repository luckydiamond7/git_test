"""Server acceptance checks; synthetic checks are not real training evidence."""
import argparse
import copy
from pathlib import Path
import sys
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import torch
from torch import nn
from D_FINE_N_UIE_Ours_6.sam_region_enhance_net import SAMRegionEnhanceNet, region_pool
from D_FINE_N_UIE_Ours_6.components import JointUIEDetector
from D_FINE_N_UIE_Ours_6.uie_objective import SAMEnhancementLoss
from E0_no_samregion.components import AblationDetector, GlobalOnlyLoss, single_region
from E0_no_samregion.protocol import identity, validate_identity, write_json


class ProbeDetector(nn.Module):
    """Small gradient probe, explicitly NOT a replacement for real N5 acceptance."""
    def __init__(self):
        super().__init__()
        self.conv = nn.Conv2d(3, 4, 1)

    def forward(self, x, targets=None):
        return self.conv(x).mean((2, 3))


def finite_nonzero(parameters):
    grads = [p.grad for p in parameters if p.grad is not None]
    assert grads and all(torch.isfinite(g).all() for g in grads)
    assert any(g.abs().sum() > 0 for g in grads)


def maximum_error(left, right):
    if isinstance(left, torch.Tensor):
        return float((left.float() - right.float()).abs().max()) if left.numel() else 0.
    if isinstance(left, dict):
        return max((maximum_error(left[k], right[k]) for k in left), default=0.)
    if isinstance(left, (tuple, list)):
        return max((maximum_error(l, r) for l, r in zip(left, right)), default=0.)
    return 0.


def core_checks(device):
    torch.manual_seed(21)
    enhancer = SAMRegionEnhanceNet().to(device)
    # Zero-initialized modulation/head masks region effects, so activate the probe.
    nn.init.normal_(enhancer.region_mlp[-1].weight, std=.02)
    nn.init.normal_(enhancer.head.weight, std=.01)
    a = AblationDetector(enhancer, ProbeDetector().to(device), 'E0', preview_count=0).eval()
    b = AblationDetector(copy.deepcopy(enhancer), copy.deepcopy(a.detector), 'E1', preview_count=0).eval()
    c = JointUIEDetector(copy.deepcopy(enhancer), copy.deepcopy(a.detector), preview_count=0).eval()
    structure = lambda m: [(n, tuple(p.shape)) for n, p in m.named_parameters()]
    assert structure(a) == structure(b) == structure(c)
    x = torch.rand(2, 3, 32, 32, device=device)
    x[1] = x[1] * .1
    labels = single_region(x)
    mean = region_pool(x, labels, 2)
    torch.testing.assert_close(mean[:, :, 1], x.mean((2, 3)))
    assert torch.isfinite(mean).all() and (mean[:, :, 0] == 0).all()
    with torch.no_grad():
        torch.testing.assert_close(a(x), b(x, sam_labels=labels), atol=1e-6, rtol=1e-5)
        torch.testing.assert_close(a.enhance(x, labels), b.enhance(x, labels), atol=1e-6, rtol=1e-5)
        multi = labels.clone()
        multi[:, :, 16:] = 2
        torch.testing.assert_close(b(x, sam_labels=multi), c(x, sam_labels=multi), atol=1e-6, rtol=1e-5)
        difference = float((b.enhance(x, multi) - b.enhance(x, labels)).abs().max())
        assert difference > 0
    a.zero_grad()
    a(x).square().mean().backward()
    finite_nonzero(a.enhancer.parameters())
    finite_nonzero(a.detector.parameters())
    a.zero_grad()
    a.enhance(x, labels).square().mean().backward()
    finite_nonzero(a.enhancer.parameters())
    assert all(p.grad is None for p in a.detector.parameters())
    try:
        validate_identity({'ablation': identity('E0', 'DUO')}, 'E1', 'DUO')
    except ValueError:
        pass
    else:
        raise AssertionError('Swapped checkpoint accepted')
    return {'synthetic_core': 'passed', 'multiregion_max_difference': difference,
            'scope': 'actual enhancer plus small detector probe; full N5 still requires real-data checks'}


def loss_checks(device):
    global_only = GlobalOnlyLoss(device).to(device)
    full = SAMEnhancementLoss(device).to(device)
    full.global_loss = global_only.global_loss
    calls = [0]
    hook = global_only.region_loss.register_forward_hook(lambda *args: calls.__setitem__(0, calls[0] + 1))
    pred = torch.rand(1, 3, 64, 64, device=device, requires_grad=True)
    target = torch.rand_like(pred)
    labels = single_region(pred)
    labels[:, :, 32:] = 2
    records = []
    try:
        for epoch in (0, 4, 9, 15):
            for amp in ((False, True) if device.type == 'cuda' else (False,)):
                global_only.set_epoch(epoch)
                full.set_epoch(epoch)
                tol = dict(atol=1e-3, rtol=1e-3) if amp else dict(atol=1e-6, rtol=1e-5)
                with torch.autocast(device_type=device.type, enabled=amp):
                    left = global_only(pred, target, labels)
                    right = full(pred, target, labels)
                    region = full.region_loss(pred, target, labels)[0]
                for l, r in zip(left[1:4], right[1:4]):
                    torch.testing.assert_close(l, r, **tol)
                expected = full.effective_region_weight * region
                torch.testing.assert_close(right[0] - left[0], expected, **tol)
                uie_weight, detection_loss = .7, pred.new_tensor(2.)
                torch.testing.assert_close((detection_loss + uie_weight * right[0]) -
                                           (detection_loss + uie_weight * left[0]),
                                           uie_weight * expected, **tol)
                records.append({'epoch': epoch, 'amp': amp, **tol,
                                'delta_error': float((right[0] - left[0] - expected).abs())})
        assert calls[0] == 0
        global_only(pred, target, labels)[0].backward()
        assert pred.grad is not None and torch.isfinite(pred.grad).all() and pred.grad.abs().sum() > 0
    finally:
        hook.remove()
    return {'loss_equivalence': records, 'E0_E1_region_forward_calls': calls[0]}


def data_checks(args):
    from unittest.mock import patch
    from E0_no_samregion.train_joint import parser, build_config, rng_state, restore_rng
    from E0_no_samregion.data import GlobalPairDataset, StrictRegionDataset
    initial = torch.load(args.initial_state, map_location='cpu', weights_only=False)
    configs = []
    for experiment in ('E0', 'E1'):
        parsed = parser(experiment).parse_args(['--dataset', args.dataset])
        configs.append(build_config(parsed, initial))
    loaders = [cfg.train_dataloader for cfg in configs]
    for loader in loaders:
        loader.set_epoch(0)
    records = []
    for index in range(min(args.samples, len(loaders[0].dataset))):
        rng = rng_state()
        with patch('D_FINE_N_UIE_Ours_6.region_data.load_region_labels', side_effect=AssertionError('E0 read SAM')):
            first = loaders[0].collate_fn([loaders[0].dataset[index]])
        restore_rng(rng)
        second = loaders[1].collate_fn([loaders[1].dataset[index]])
        torch.testing.assert_close(first[0], second[0], atol=0, rtol=0)
        for key in ('boxes', 'labels', 'image_id'):
            torch.testing.assert_close(first[1][0][key], second[1][0][key], atol=0, rtol=0)
        records.append(first[1][0]['image_path'])
    p = parser().parse_args(['--dataset', args.dataset])
    first = GlobalPairDataset(p.uie_train_input, p.uie_train_target, p.uie_resize, augment=True)
    second = StrictRegionDataset(p.uie_train_input, p.uie_train_target, p.uie_train_regions, p.uie_resize, augment=True)
    for index in range(min(args.samples, len(first))):
        rng = rng_state()
        left = first[index]
        restore_rng(rng)
        right = second[index]
        for l, r in zip(left[:2], right[:2]):
            torch.testing.assert_close(l, r, atol=0, rtol=0)
    # Both real complete models must have exactly the same registered structure.
    models = [c.model for c in configs]
    assert [(n, p.shape) for n, p in models[0].named_parameters()] == [(n, p.shape) for n, p in models[1].named_parameters()]
    for model in models:
        model.load_state_dict(initial['model'], strict=True)
        model.preview_count = 0
        model.to(args.device).eval()
    image, targets = loaders[1].collate_fn([loaders[1].dataset[0]])
    image = image.to(args.device)
    labels = torch.stack([t['sam_labels'] for t in targets]).to(args.device)
    historical = JointUIEDetector(models[1].enhancer, models[1].detector, preview_count=0).eval()
    with torch.inference_mode():
        left, right = models[0](image), models[1](image, sam_labels=single_region(image))
        torch.testing.assert_close(left, right, atol=1e-6, rtol=1e-5)
        e0_e1_error = maximum_error(left, right)
        left, right = models[1](image, sam_labels=labels), historical(image, sam_labels=labels)
        torch.testing.assert_close(left, right, atol=1e-6, rtol=1e-5)
        e1_e2_error = maximum_error(left, right)
    checks = {'real_RGB_alignment': 'passed', 'detection_paths': records,
            'full_N5_controlled_inference': 'passed',
            'E0_E1_single_region_max_abs_error': e0_e1_error,
            'E1_E2_real_region_max_abs_error': e1_e2_error,
            'LSUI_samples': min(args.samples, len(first))}
    if args.loss:
        model = models[1].train()
        moved = [{k: v.to(args.device) if isinstance(v, torch.Tensor) else v for k, v in t.items()}
                 for t in targets]
        criterion = configs[1].criterion.to(args.device).train()
        model.zero_grad(set_to_none=True)
        outputs = model(image, targets=moved)
        loss = sum(criterion(outputs, moved, epoch=0, step=0, global_step=0, epoch_step=1).values())
        loss.backward()
        finite_nonzero(model.enhancer.parameters())
        finite_nonzero(model.detector.parameters())
        model.zero_grad(set_to_none=True)
        x, y, lab, _ = second[0]
        objective = GlobalOnlyLoss(torch.device(args.device)).to(args.device)
        prediction = model.enhance(x[None].to(args.device), lab[None].to(args.device))
        objective(prediction, y[None].to(args.device), lab[None].to(args.device))[0].backward()
        finite_nonzero(model.enhancer.parameters())
        assert all(p.grad is None for p in model.detector.parameters())
        checks['separate_real_detection_and_LSUI_gradients'] = 'passed'
    return checks


def update_checks(initial_path, checkpoint_path):
    from E0_no_samregion.train_joint import parser, build_config
    initial = torch.load(initial_path, map_location='cpu', weights_only=False)
    checkpoint = torch.load(checkpoint_path, map_location='cpu', weights_only=False)
    meta = checkpoint['ablation']
    validate_identity(initial, meta['experiment'], meta['dataset'])
    changes = {}
    for prefix in ('enhancer.', 'detector.'):
        changed = [k for k, v in initial['model'].items() if k.startswith(prefix)
                   and v.is_floating_point() and not torch.equal(v, checkpoint['model'][k])
                   and not k.endswith(('running_mean', 'running_var'))]
        assert changed, f'No actual parameter update in {prefix}'
        assert all(torch.isfinite(v).all() for k, v in checkpoint['model'].items() if k.startswith(prefix))
        changes[prefix] = changed
    args = parser(meta['experiment']).parse_args(['--dataset', meta['dataset']])
    cfg = build_config(args, checkpoint)
    cfg.model.load_state_dict(checkpoint['model'], strict=True)
    cfg.model.preview_count = 0
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    cfg.model.to(device).eval()
    loader = cfg.val_dataloader
    images, targets = loader.collate_fn([loader.dataset[0]])
    with torch.inference_mode():
        outputs = cfg.model(images.to(device), sam_labels=torch.stack([t['sam_labels'] for t in targets]).to(device))
    for key in ('pred_boxes', 'pred_logits'):
        assert torch.isfinite(outputs[key]).all(), key
    return {'updated_parameters': changes, 'checkpoint': checkpoint_path,
            'reloaded_validation_forward': 'passed'}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--device', default='cpu')
    p.add_argument('--loss', action='store_true', help='Requires cached VGG19-BN weights')
    p.add_argument('--real-data', action='store_true')
    p.add_argument('--dataset', choices=['DUO', 'UTDAC2020'], default='DUO')
    p.add_argument('--initial-state')
    p.add_argument('--initial-model')
    p.add_argument('--checkpoint')
    p.add_argument('--samples', type=int, default=8)
    p.add_argument('--output', required=True)
    args = p.parse_args()
    result = core_checks(torch.device(args.device))
    if args.loss:
        result.update(loss_checks(torch.device(args.device)))
    if args.real_data:
        if not args.initial_state:
            p.error('--real-data requires --initial-state')
        result.update(data_checks(args))
    if args.checkpoint:
        if not args.initial_model:
            p.error('--checkpoint requires --initial-model')
        result.update(update_checks(args.initial_model, args.checkpoint))
    write_json(args.output, result)
    print(result)


if __name__ == '__main__':
    main()
