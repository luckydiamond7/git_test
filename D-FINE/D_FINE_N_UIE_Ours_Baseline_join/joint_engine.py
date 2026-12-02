"""One-epoch Baseline_join joint loop; losses and enhancement flow are unchanged from V2."""

import math

import torch
from torch.utils.tensorboard import SummaryWriter

from src.misc import MetricLogger, SmoothedValue, dist_utils


def _next_uie_batch(iterator, loader):
    try:
        return next(iterator), iterator
    except StopIteration:
        iterator = iter(loader)
        return next(iterator), iterator


def train_one_epoch_joint(
    model,
    detection_criterion,
    detection_loader,
    uie_loader,
    uie_criterion,
    optimizer,
    device,
    epoch,
    uie_loss_weight=1.0,
    max_norm=0,
    **kwargs,
):
    model.train()
    detection_criterion.train()
    uie_criterion.train()
    uie_criterion.set_epoch(epoch)
    metric_logger = MetricLogger(delimiter="  ")
    metric_logger.add_meter("lr", SmoothedValue(window_size=1, fmt="{value:.6f}"))
    metric_logger.add_meter("uie_lr", SmoothedValue(window_size=1, fmt="{value:.6f}"))
    epochs = kwargs.get("epochs")
    header = f"Baseline_join baseline joint epoch: [{epoch}/{epochs}]"
    print_freq = kwargs.get("print_freq", 10)
    writer: SummaryWriter = kwargs.get("writer")
    ema = kwargs.get("ema")
    scaler = kwargs.get("scaler")
    lr_warmup_scheduler = kwargs.get("lr_warmup_scheduler")
    max_train_steps = kwargs.get("max_train_steps", 0)

    uie_iterator = iter(uie_loader)
    for step, (samples, targets) in enumerate(
        metric_logger.log_every(detection_loader, print_freq, header)
    ):
        if max_train_steps > 0 and step >= max_train_steps:
            break
        (uie_inputs, uie_targets, uie_labels, _), uie_iterator = _next_uie_batch(
            uie_iterator, uie_loader
        )
        global_step = epoch * len(detection_loader) + step
        metas = {
            "epoch": epoch,
            "step": step,
            "global_step": global_step,
            "epoch_step": len(detection_loader),
        }
        samples = samples.to(device, non_blocking=True)
        targets = [
            {
                key: value.to(device) if isinstance(value, torch.Tensor) else value
                for key, value in target.items()
            }
            for target in targets
        ]
        uie_inputs = uie_inputs.to(device, non_blocking=True)
        uie_targets = uie_targets.to(device, non_blocking=True)
        uie_labels = uie_labels.to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)

        updated = True
        if scaler is not None and scaler.is_enabled():
            with torch.autocast(device_type=device.type, cache_enabled=True):
                detection_outputs, uie_outputs = model(
                    samples,
                    targets=targets,
                    uie_inputs=uie_inputs,
                    uie_labels=uie_labels,
                    joint_train=True,
                )
            with torch.autocast(device_type=device.type, enabled=False):
                detection_loss_dict = detection_criterion(
                    detection_outputs, targets, **metas
                )
                detection_loss = sum(detection_loss_dict.values())
                uie_loss, uie_mse, uie_vgg, uie_ssim, uie_rmse, uie_rssim = uie_criterion(
                    uie_outputs.float(), uie_targets.float(), uie_labels
                )
                total_loss = detection_loss + uie_loss_weight * uie_loss
            if not torch.isfinite(total_loss).all():
                raise FloatingPointError(f"Non-finite joint loss at epoch={epoch}, step={step}")
            scaler.scale(total_loss).backward()
            if max_norm > 0:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm)
            previous_scale = scaler.get_scale()
            scaler.step(optimizer)
            scaler.update()
            updated = scaler.get_scale() >= previous_scale
        else:
            detection_outputs, uie_outputs = model(
                samples,
                targets=targets,
                uie_inputs=uie_inputs,
                uie_labels=uie_labels,
                joint_train=True,
            )
            detection_loss_dict = detection_criterion(detection_outputs, targets, **metas)
            detection_loss = sum(detection_loss_dict.values())
            uie_loss, uie_mse, uie_vgg, uie_ssim, uie_rmse, uie_rssim = uie_criterion(uie_outputs, uie_targets, uie_labels)
            total_loss = detection_loss + uie_loss_weight * uie_loss
            if not torch.isfinite(total_loss).all():
                raise FloatingPointError(f"Non-finite joint loss at epoch={epoch}, step={step}")
            total_loss.backward()
            if max_norm > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm)
            optimizer.step()

        if updated and ema is not None:
            ema.update(model)
        if updated and lr_warmup_scheduler is not None:
            lr_warmup_scheduler.step()

        detection_reduced = dist_utils.reduce_dict(detection_loss_dict)
        joint_reduced = dist_utils.reduce_dict(
            {
                "loss_uie": uie_loss.detach(),
                "loss_uie_mse": uie_mse.detach(),
                "loss_uie_vgg": uie_vgg.detach(),
                "loss_uie_ssim": uie_ssim.detach(),
                "loss_uie_region_mse": uie_rmse.detach(),
                "loss_uie_region_ssim": uie_rssim.detach(),
                "loss_detection": detection_loss.detach(),
                "loss_joint": total_loss.detach(),
            }
        )
        loss_value = joint_reduced["loss_joint"]
        if not math.isfinite(loss_value.item()):
            print(f"Non-finite Baseline_join joint loss {loss_value.item()}, stopping")
            print(detection_reduced)
            print(joint_reduced)
            raise FloatingPointError("Non-finite reduced joint loss")

        metric_logger.update(loss=loss_value, **detection_reduced, **joint_reduced)
        metric_logger.update(lr=optimizer.param_groups[0]["lr"])
        enhancer_lr = next(
            (group["lr"] for group in optimizer.param_groups if group.get("joint_uie")),
            optimizer.param_groups[0]["lr"],
        )
        metric_logger.update(uie_lr=enhancer_lr)
        metric_logger.update(optimizer_updates=int(updated))

        if writer and dist_utils.is_main_process() and global_step % 10 == 0:
            for key, value in joint_reduced.items():
                writer.add_scalar(f"BaselineJoint/{key}", value.item(), global_step)
            for key, value in detection_reduced.items():
                writer.add_scalar(f"Detection/{key}", value.item(), global_step)

    metric_logger.synchronize_between_processes()
    print("Averaged Baseline_join baseline joint stats:", metric_logger)
    return {key: meter.global_avg for key, meter in metric_logger.meters.items()}



