"""Real-data gradient isolation, one optimizer iteration, validation and checkpoint round trip.

Accepts train_joint.py arguments; use an empty --output-dir and --summary-dir.
No synthetic samples, substituted losses, random VGG or fallback SAM masks.
"""
import json
import sys
from pathlib import Path
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from D_FINE_N_UIE_Ours_Baseline_join.train_joint import build_parser, build_config
from D_FINE_N_UIE_Ours_Baseline_join.joint_solver import BaselineJointSolver
from D_FINE_N_UIE_Ours_Baseline_join.joint_engine import train_one_epoch_joint
from D_FINE_N_UIE_Ours_Baseline_join.det_engine import evaluate
from D_FINE_N_UIE_Ours_Baseline_join.config import JointYAMLConfig


def gradients(parameters, name):
    values = [p.grad for p in parameters if p.grad is not None]
    if not values or not all(torch.isfinite(v).all() for v in values):
        raise AssertionError(f'{name}: absent/nonfinite gradients')
    total = sum(v.detach().abs().sum().item() for v in values)
    if total <= 0:
        raise AssertionError(f'{name}: zero gradients')
    return total


def main():
    args = build_parser().parse_args()
    if not args.tuning or args.resume:
        raise ValueError('Verification requires -t weights/dfine_n_coco.pth without --resume')
    args.preview_count = 0
    cfg = build_config(args)
    for directory in (cfg.output_dir, cfg.summary_dir):
        if directory and Path(directory).exists() and any(Path(directory).iterdir()):
            raise FileExistsError(f'Use an empty verification directory: {directory}')
    baseline = JointYAMLConfig(str(ROOT / 'D_FINE_N_Baseline/dfine_hgnetv2_n_duo_baseline.yml'))
    baseline.yaml_cfg['HGNetv2']['pretrained'] = False
    baseline.yaml_cfg['num_classes'] = cfg.yaml_cfg['num_classes']
    reference = baseline.model
    assert {k: v.shape for k, v in reference.state_dict().items()} == {
        k: v.shape for k, v in cfg.model.detector.state_dict().items()}
    assert type(baseline.criterion) is type(cfg.criterion)
    del baseline
    solver = BaselineJointSolver(cfg, args)
    solver.train()
    model = solver.model
    model.train()
    solver.train_dataloader.set_epoch(0)
    images, targets = next(iter(solver.train_dataloader))
    images = images.to(solver.device)
    targets = [{k: v.to(solver.device) if isinstance(v, torch.Tensor) else v
                for k, v in target.items()} for target in targets]
    assert images.ndim == 4 and images.shape[1] == 3
    assert images.min() >= 0 and images.max() <= 1
    module = solver._joint_module(model)
    report = {'baseline_structure_and_criterion': True,
              'detector_initialization': solver.detector_transfer_report}
    # Compare the full baseline predictions on exactly the same enhanced real images.
    reference.load_state_dict(module.detector.state_dict(), strict=True)
    reference.to(solver.device).eval()
    module.eval()
    with torch.no_grad():
        enhanced = module.enhance(images, torch.stack([t['sam_labels'] for t in targets])).clamp(0, 1)
        actual, expected = module.detector(enhanced), reference(enhanced)
        errors = {key: (actual[key] - expected[key]).abs().max().item()
                  for key in ('pred_logits', 'pred_boxes')}
        assert all(error < 1e-6 for error in errors.values()), errors
        report['baseline_prediction_max_errors'] = errors
    del reference, enhanced, actual, expected
    module.train()
    # Isolate source 1: only original detection losses, no LSUI loss in this backward.
    solver.optimizer.zero_grad(set_to_none=True)
    outputs = model(images, targets=targets)
    detection = sum(solver.criterion(outputs, targets, epoch=0).values())
    assert torch.isfinite(detection)
    detection.backward()
    report['detection_loss'] = detection.item()
    report['detection_to_SAM_gradient_L1'] = gradients(module.enhancer.parameters(), 'detection -> SAM')
    report['detection_to_detector_gradient_L1'] = gradients(module.detector.parameters(), 'detection -> detector')
    del outputs, detection, images, targets
    # Isolate source 2: true paired LSUI input/target + original full VGG/SSIM/region loss.
    solver.optimizer.zero_grad(set_to_none=True)
    inputs, target, labels, names = next(iter(solver.uie_loader))
    inputs, target, labels = (value.to(solver.device) for value in (inputs, target, labels))
    solver.uie_criterion.set_epoch(0)
    prediction = module.enhance(inputs, labels)
    assert prediction.shape == target.shape
    enhancement = solver.uie_criterion(prediction, target, labels)[0]
    assert torch.isfinite(enhancement)
    enhancement.backward()
    report['enhancement_loss'] = enhancement.item()
    report['enhancement_to_SAM_gradient_L1'] = gradients(module.enhancer.parameters(), 'enhancement -> SAM')
    assert all(p.grad is None for p in module.detector.parameters())
    del prediction, enhancement, inputs, target, labels
    solver.optimizer.zero_grad(set_to_none=True)
    before = {name: [p.detach().cpu().clone() for p in getattr(module, name).parameters()]
              for name in ('enhancer', 'detector')}
    updates = [0]
    original_step = solver.optimizer.step
    def counted_step(*positional, **keyword):
        result = original_step(*positional, **keyword)
        updates[0] += 1
        return result
    solver.optimizer.step = counted_step
    stats = train_one_epoch_joint(model, solver.criterion, solver.train_dataloader,
        solver.uie_loader, solver.uie_criterion, solver.optimizer, solver.device, epoch=0,
        uie_loss_weight=1.0, max_norm=cfg.clip_max_norm, max_train_steps=1,
        epochs=cfg.epochs, print_freq=1, scaler=solver.scaler, ema=solver.ema,
        lr_warmup_scheduler=solver.lr_warmup_scheduler)
    solver.optimizer.step = original_step
    assert updates[0] == 1, 'AMP skipped optimizer update; verification has not passed'
    assert abs(stats['loss_joint'] - stats['loss_detection'] - stats['loss_uie']) < 1e-3
    for name in before:
        assert any(not torch.equal(old, p.detach().cpu())
                   for old, p in zip(before[name], getattr(module, name).parameters())), name
    solver.last_epoch = 0
    path = solver.output_dir / 'verification_joint.pth'
    torch.save(solver.state_dict(), path)
    saved = torch.load(path, map_location='cpu', weights_only=False)
    solver.load_state_dict(saved)
    validation, _ = evaluate(solver.ema.module if solver.ema else model, solver.criterion,
        solver.postprocessor, solver._limit_loader(solver.val_dataloader, 1),
        solver.evaluator, solver.device, epoch=0, use_wandb=False)
    report.update(training_stats=stats, actual_optimizer_updates=updates[0],
                  checkpoint_round_trip=True, checkpoint=str(path), validation=validation,
                  AMP_requested=bool(args.use_amp), LSUI_sample_names=list(names))
    report_path = solver.output_dir / 'verification.json'
    report_path.write_text(json.dumps(report, indent=2), encoding='utf-8')
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
