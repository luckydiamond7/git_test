"""Independent objectives with configurable detector accumulation."""
import torch

from src.misc import MetricLogger, SmoothedValue, dist_utils


def _next_uie_batch(iterator, loader):
    try:
        return next(iterator), iterator
    except StopIteration:
        iterator = iter(loader)
        return next(iterator), iterator


def _backward(loss, scaler):
    (scaler.scale(loss) if scaler is not None else loss).backward()


def _step(optimizer, parameters, scaler, max_norm):
    if scaler is not None:
        if max_norm > 0:
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(parameters, max_norm)
        scaler.step(optimizer)
        scaler.update()
    else:
        if max_norm > 0:
            torch.nn.utils.clip_grad_norm_(parameters, max_norm)
        optimizer.step()
    optimizer.zero_grad(set_to_none=True)


def train_one_epoch_independent(
    model, detection_criterion, detection_loader, uie_loader, uie_criterion,
    optimizer, device, epoch, uie_optimizer, uie_loss_weight=1.0,
    max_norm=0, gradient_accumulation_steps=4, **kwargs,
):
    if type(gradient_accumulation_steps) is not int or gradient_accumulation_steps < 1:
        raise ValueError("gradient_accumulation_steps must be a positive integer")
    model.train()
    detection_criterion.train()
    uie_criterion.train()
    uie_criterion.set_epoch(epoch)
    metrics = MetricLogger(delimiter="  ")
    for key in ["lr", "uie_lr"]:
        metrics.add_meter(key, SmoothedValue(window_size=1, fmt="{value:.6f}"))
    module = dist_utils.de_parallel(model)
    detector_parameters = list(module.detector.parameters())
    enhancer_parameters = list(module.enhancer.parameters())
    scaler, uie_scaler = kwargs.get("scaler"), kwargs.get("uie_scaler")
    ema, writer = kwargs.get("ema"), kwargs.get("writer")
    count = len(detection_loader)
    if kwargs.get("max_train_steps", 0) > 0:
        count = min(count, kwargs["max_train_steps"])
    updates_per_epoch = count // gradient_accumulation_steps
    usable = updates_per_epoch * gradient_accumulation_steps
    iterator = iter(uie_loader)
    optimizer.zero_grad(set_to_none=True)
    uie_optimizer.zero_grad(set_to_none=True)
    header = f"Ours_6_no_join_1 epoch: [{epoch}/{kwargs.get('epochs')}]"
    detector_updates = enhancement_updates = 0
    for step, (samples, targets) in enumerate(
        metrics.log_every(detection_loader, kwargs.get("print_freq", 10), header)
    ):
        if step >= count:
            break
        (inputs, truth, labels, _), iterator = _next_uie_batch(iterator, uie_loader)
        inputs, truth, labels = (x.to(device, non_blocking=True)
                                 for x in (inputs, truth, labels))
        uie_optimizer.zero_grad(set_to_none=True)
        active = step < usable
        should_step = active and (step + 1) % gradient_accumulation_steps == 0
        micro_global = epoch * len(detection_loader) + step
        update_step = step // gradient_accumulation_steps
        metas = dict(epoch=epoch, step=update_step,
                     global_step=epoch * updates_per_epoch + update_step,
                     epoch_step=updates_per_epoch)
        with torch.autocast(device_type=device.type,
                            enabled=scaler is not None and device.type == "cuda"):
            if active:
                samples = samples.to(device, non_blocking=True)
                targets = [{k: v.to(device) if isinstance(v, torch.Tensor) else v
                            for k, v in target.items()} for target in targets]
                detections, enhanced_lsui = model(
                    samples, targets=targets, uie_inputs=inputs, uie_labels=labels,
                    independent_train=True,
                )
            else:
                # Match Baseline's detector tail policy while keeping every LSUI update.
                enhanced_lsui = module.enhance(inputs, labels)
        with torch.autocast(device_type=device.type, enabled=False):
            if active:
                detection_losses = detection_criterion(detections, targets, **metas)
                detection_loss = sum(detection_losses.values())
            uie_loss, mse, vgg, ssim, region_mse, region_ssim = uie_criterion(
                enhanced_lsui.float(), truth.float(), labels)
            enhancement_objective = uie_loss_weight * uie_loss
        finite = torch.isfinite(enhancement_objective.detach())
        if active:
            finite = finite & torch.isfinite(detection_loss.detach())
        if not bool(finite.item()):
            raise FloatingPointError("Non-finite independent detection/enhancement loss")
        if active:
            _backward(detection_loss / gradient_accumulation_steps, scaler)
            if any(p.grad is not None for p in enhancer_parameters):
                raise RuntimeError("Detection loss leaked into enhancement parameters")
            if should_step:
                _step(optimizer, detector_parameters, scaler, max_norm)
                detector_updates += 1
        _backward(enhancement_objective, uie_scaler)
        _step(uie_optimizer, enhancer_parameters, uie_scaler, max_norm)
        enhancement_updates += 1
        if ema is not None:
            ema.update(model, detector_step=should_step)
        if should_step and kwargs.get("lr_warmup_scheduler") is not None:
            kwargs["lr_warmup_scheduler"].step()
        if kwargs.get("uie_lr_warmup_scheduler") is not None:
            kwargs["uie_lr_warmup_scheduler"].step()
        reduced = dist_utils.reduce_dict(detection_losses) if active else {}
        separate = dict(loss_uie=uie_loss.detach(),
                        loss_uie_objective=enhancement_objective.detach(),
                        loss_uie_mse=mse.detach(), loss_uie_vgg=vgg.detach(),
                        loss_uie_ssim=ssim.detach(),
                        loss_uie_region_mse=region_mse.detach(),
                        loss_uie_region_ssim=region_ssim.detach())
        if active:
            separate["loss_detection"] = detection_loss.detach()
        separate = dist_utils.reduce_dict(separate)
        metrics.update(**reduced, **separate)
        metrics.update(lr=optimizer.param_groups[0]["lr"],
                       uie_lr=uie_optimizer.param_groups[0]["lr"])
        if writer and dist_utils.is_main_process() and micro_global % 10 == 0:
            for key, value in {**reduced, **separate}.items():
                writer.add_scalar(f"Ours6NoJoin1/{key}", value.item(), micro_global)
    metrics.synchronize_between_processes()
    print("Averaged Ours_6_no_join_1 independent stats:", metrics)
    stats = {key: meter.global_avg for key, meter in metrics.meters.items()}
    stats.update(detector_updates=detector_updates, enhancement_updates=enhancement_updates)
    return stats
