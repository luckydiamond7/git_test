"""One real detector update with the configured AMP and accumulation policy."""
from itertools import islice
import torch
from D_FINE_N_UIE_Ours_N_5.det_engine import train_one_epoch
from D_FINE_N_UIE_Ours_N_5.low_rank import LowRankPointwise
from src.misc import dist_utils


def verify(solver):
    solver.train()
    model = dist_utils.de_parallel(solver.model)
    expected_strides = [8, 16, 32]
    low_rank = [name for name, module in model.named_modules() if isinstance(module, LowRankPointwise)]
    expected_low_rank = {f"backbone.stages.{stage}.blocks.{block}.aggregation.{layer}.conv"
                         for stage, block in [(2, 1), (3, 0)] for layer in (0, 1)}
    expected_low_rank.update(f"encoder.input_proj.{level}.conv" for level in (0, 1))
    assert set(low_rank) == expected_low_rank
    assert hasattr(model.encoder, "bridge") == True
    assert model.decoder.feat_strides == expected_strides
    assert model.decoder.num_queries == 300
    parameters = [p for p in model.parameters() if p.requires_grad]
    members = [id(p) for group in solver.optimizer.param_groups for p in group["params"]]
    assert len(members) == len(parameters) and set(members) == {id(p) for p in parameters}
    before = [p.detach().clone() for p in parameters]
    updates = []

    def inspect_gradients(optimizer, args, kwargs):
        grads = [p.grad for p in parameters if p.grad is not None]
        assert grads and all(torch.isfinite(g).all() for g in grads)
        assert any(g.count_nonzero() for g in grads)
        updates.append(True)

    def inspect_outputs(module, args, outputs):
        assert outputs["pred_logits"].shape[1] == 300
        assert ("fine_objectness_logits" in outputs) == True

    solver.train_dataloader.set_epoch(0)
    batches = list(islice(solver.train_dataloader, 4))
    assert len(batches) == 4
    def inspect_features(module, args, features):
        height, width = batches[0][0].shape[-2:]
        assert [tuple(x.shape[-2:]) for x in features] == [(height // s, width // s) for s in expected_strides]

    hooks = [solver.optimizer.register_step_pre_hook(inspect_gradients),
             model.decoder.register_forward_hook(inspect_outputs),
             model.encoder.register_forward_hook(inspect_features)]
    try:
        for attempt in range(8):
            scale = solver.scaler.get_scale() if solver.scaler else None
            train_one_epoch(model, solver.criterion, batches, solver.optimizer, solver.device,
                            epoch=0, use_wandb=False, gradient_accumulation_steps=4,
                            scaler=solver.scaler, ema=solver.ema, max_norm=solver.cfg.clip_max_norm,
                            lr_warmup_scheduler=solver.lr_warmup_scheduler, output_dir=solver.output_dir)
            if updates:
                break
            if scale is None or solver.scaler.get_scale() >= scale:
                raise RuntimeError("Optimizer skipped without AMP backoff")
    finally:
        for hook in hooks:
            hook.remove()
    assert len(updates) == 1 and any(not torch.equal(p, old) for p, old in zip(parameters, before))
    path = solver.output_dir / "verify_step.pth"
    torch.save(solver.state_dict(), path)
    with torch.no_grad():
        saved = parameters[0].clone()
        parameters[0].zero_()
    solver.load_resume_state(str(path))
    assert torch.equal(parameters[0], saved)
    with torch.inference_mode():
        images, targets = next(iter(solver.val_dataloader))
        inference = solver.ema.module if solver.ema else model
        pred = inference.eval()(images.to(solver.device))
        sizes = torch.stack([t["orig_size"] for t in targets]).to(solver.device)
        assert torch.isfinite(pred["pred_boxes"]).all()
        assert len(solver.postprocessor(pred, sizes)) == len(images)
    print(f"PASS: real optimizer update, checkpoint reload and validation batch: {path}")
