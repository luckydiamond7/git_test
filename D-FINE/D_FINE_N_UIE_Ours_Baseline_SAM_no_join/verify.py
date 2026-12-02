"""Verify one effective baseline optimizer step on real samples, then reload and infer."""

from itertools import islice

import torch

from D_FINE_N_Baseline.det_engine import train_one_epoch
from src.misc import dist_utils


def verify_iteration(solver):
    solver.train()
    model = dist_utils.de_parallel(solver.model)
    if (type(model).__name__, type(model.backbone).__name__,
            type(model.encoder).__name__, type(model.decoder).__name__) != (
            "DFINE", "HGNetv2", "HybridEncoder", "DFINETransformer"):
        raise RuntimeError("Unexpected baseline detector architecture")
    if (type(solver.criterion).__name__, type(solver.criterion.matcher).__name__,
            type(solver.postprocessor).__name__) != (
            "DFINECriterion", "HungarianMatcher", "DFINEPostProcessor"):
        raise RuntimeError("Unexpected baseline criterion, matcher or postprocessor")
    source = torch.load(solver.cfg.tuning, map_location="cpu")
    pretrained = source["ema"]["module"] if "ema" in source else source["model"]
    for prefix in ("backbone.", "encoder.", "decoder."):
        if not any(
            name in pretrained and torch.equal(param.detach().cpu(), pretrained[name])
            for name, param in model.named_parameters() if name.startswith(prefix)
        ):
            raise RuntimeError(f"No loaded pretrained tensor found in {prefix}")
    del source, pretrained
    network = solver.enhancer.network
    sam_before = {key: value.detach().clone() for key, value in network.state_dict().items()}
    detector_params = [p for p in model.parameters() if p.requires_grad]
    detector_before = [p.detach().clone() for p in detector_params]
    sam_params = list(network.parameters())
    optimizer_ids = {id(p) for group in solver.optimizer.param_groups for p in group["params"]}
    if optimizer_ids != {id(p) for p in detector_params} or any(id(p) in optimizer_ids for p in sam_params):
        raise RuntimeError("Optimizer membership differs from trainable detector parameters")
    steps = 0

    def check_optimizer_step(optimizer, args, kwargs):
        gradients = [p.grad for p in detector_params if p.grad is not None]
        if not gradients or not all(torch.isfinite(g).all().item() for g in gradients):
            raise RuntimeError("Detector gradients missing or nonfinite")
        if not any(torch.count_nonzero(g).item() for g in gradients):
            raise RuntimeError("All detector gradients are zero")

    def record_optimizer_step(optimizer, args, kwargs):
        nonlocal steps
        steps += 1

    accumulation = solver.cfg.yaml_cfg["gradient_accumulation_steps"]
    solver.train_dataloader.set_epoch(0)
    if len(solver.train_dataloader) < accumulation:
        raise RuntimeError("Insufficient real batches for one optimizer step")
    batches = list(islice(solver.train_dataloader, accumulation))
    for images, _ in batches:
        if not torch.isfinite(images).all().item():
            raise RuntimeError("Enhanced images contain nonfinite values")
    pre_hook = solver.optimizer.register_step_pre_hook(check_optimizer_step)
    post_hook = solver.optimizer.register_step_post_hook(record_optimizer_step)
    try:
        for attempt in range(1, 9):
            scale_before = solver.scaler.get_scale() if solver.scaler is not None else None
            step_lrs = [group["lr"] for group in solver.optimizer.param_groups]
            losses = train_one_epoch(
                solver.model, solver.criterion, batches, solver.optimizer, solver.device,
                epoch=0, use_wandb=False, max_norm=solver.cfg.clip_max_norm,
                gradient_accumulation_steps=accumulation, scaler=solver.scaler, ema=solver.ema,
                lr_warmup_scheduler=solver.lr_warmup_scheduler,
            )
            if steps:
                print(f"Detector optimizer ran on attempt {attempt}; lr={step_lrs}")
                break
            scale_after = solver.scaler.get_scale() if solver.scaler is not None else None
            if scale_before is None or scale_after >= scale_before:
                raise RuntimeError("Baseline skipped the optimizer step without AMP scale backoff")
            print(f"AMP skipped optimizer step on attempt {attempt}/8; scale {scale_before} -> {scale_after}")
    finally:
        pre_hook.remove()
        post_hook.remove()
    if steps != 1:
        raise RuntimeError(f"Expected one completed optimizer step within eight attempts, got {steps}")
    if not any(
        not torch.equal(before, after) for before, after in zip(detector_before, detector_params)
    ):
        raise RuntimeError(f"Optimizer ran but detector parameters did not change; lr={step_lrs}")
    if any(p.requires_grad or p.grad is not None for p in sam_params) or any(
        module.training for module in network.modules()
    ):
        raise RuntimeError("SAM was trainable or in training mode")
    if any(not torch.equal(sam_before[key], value) for key, value in network.state_dict().items()):
        raise RuntimeError("SAM parameters or persistent buffers changed")
    checkpoint = solver.output_dir / "verify_step.pth"
    torch.save(solver.state_dict(), checkpoint)
    # Prove the resume path restores a changed detector tensor.
    param = detector_params[0]
    with torch.no_grad():
        expected = param.detach().clone()
        param.add_(1)
    solver.load_resume_state(str(checkpoint))
    if not torch.equal(param, expected):
        raise RuntimeError("Resume failed to restore detector weights")
    with torch.no_grad():
        images, targets = next(iter(solver.val_dataloader))
        inference = solver.ema.module if solver.ema else solver.model
        inference.eval()
        predictions = inference(images)
        if not all(torch.isfinite(predictions[key]).all().item() for key in ("pred_logits", "pred_boxes")):
            raise RuntimeError("Nonfinite validation predictions")
        sizes = torch.stack([target["orig_size"] for target in targets]).to(solver.device)
        results = solver.postprocessor(predictions, sizes)
        if len(results) != images.shape[0]:
            raise RuntimeError("Postprocessor output count differs from validation batch")
    print(f"Verified one detector optimizer step, frozen SAM, checkpoint reload and validation batch: {checkpoint}")
    print(f"Baseline training metrics: {losses}")
