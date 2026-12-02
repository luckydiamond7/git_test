"""Accumulate the entire joint objective; only update at window boundaries."""
import itertools
import torch
from src.misc import MetricLogger, SmoothedValue, dist_utils
from D_FINE_N_UIE_Ours_6.joint_engine import _next_uie_batch
from .accumulation import validate_steps, window


def train_one_epoch_joint(model, detection_criterion, detection_loader, uie_loader,
                         uie_criterion, optimizer, device, epoch, uie_loss_weight=1.,
                         max_norm=0, **kwargs):
    accumulation = validate_steps(kwargs.get('gradient_accumulation_steps', 1))
    limit = kwargs.get('max_train_steps', 0)
    total = min(len(detection_loader), limit) if limit > 0 else len(detection_loader)
    if total < 1:
        raise ValueError('No training batches')
    model.train()
    detection_criterion.train()
    uie_criterion.train()
    uie_criterion.set_epoch(epoch)
    scaler, ema = kwargs.get('scaler'), kwargs.get('ema')
    warmup, writer = kwargs.get('lr_warmup_scheduler'), kwargs.get('writer')
    metrics = MetricLogger(delimiter='  ')
    metrics.add_meter('lr', SmoothedValue(window_size=1, fmt='{value:.6f}'))
    metrics.add_meter('uie_lr', SmoothedValue(window_size=1, fmt='{value:.6f}'))
    uie_iterator = iter(uie_loader)
    updates, skipped = 0, 0
    optimizer.zero_grad(set_to_none=True)

    class LimitedBatches:
        def __len__(self):
            return total
        def __iter__(self):
            return itertools.islice(detection_loader, total)

    for step, (samples, targets) in enumerate(metrics.log_every(
            LimitedBatches(), kwargs.get('print_freq', 10),
            f'Joint epoch [{epoch}/{kwargs.get("epochs")}] accumulation={accumulation}')):
        (inputs, references, labels, _), uie_iterator = _next_uie_batch(uie_iterator, uie_loader)
        samples = samples.to(device, non_blocking=True)
        targets = [{k: v.to(device) if isinstance(v, torch.Tensor) else v for k, v in t.items()}
                   for t in targets]
        inputs, references, labels = (t.to(device, non_blocking=True) for t in (inputs, references, labels))
        global_step = epoch * len(detection_loader) + step
        metas = dict(epoch=epoch, step=step, global_step=global_step, epoch_step=len(detection_loader))
        with torch.autocast(device_type=device.type, enabled=scaler is not None, cache_enabled=True):
            outputs, enhanced = model(samples, targets=targets, uie_inputs=inputs,
                                      uie_labels=labels, joint_train=True)
        with torch.autocast(device_type=device.type, enabled=False):
            detection = detection_criterion(outputs, targets, **metas)
            detection_loss = sum(detection.values())
            uie_loss, mse, vgg, structural, rmse, rssim = uie_criterion(
                enhanced.float(), references.float(), labels)
            total_loss = detection_loss + uie_loss_weight * uie_loss
        if not torch.isfinite(total_loss.detach()).all():
            optimizer.zero_grad(set_to_none=True)
            raise FloatingPointError(f'Nonfinite joint loss at epoch={epoch}, step={step}')
        divisor, boundary = window(step, total, accumulation)
        loss = total_loss / divisor  # final partial window uses its actual batch count
        if scaler is None:
            loss.backward()
        else:
            scaler.scale(loss).backward()
        if boundary:
            if scaler is not None:
                scaler.unscale_(optimizer)
            if max_norm > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm)
            if scaler is None:
                if any(p.grad is not None and not torch.isfinite(p.grad).all() for p in model.parameters()):
                    optimizer.zero_grad(set_to_none=True)
                    raise FloatingPointError('Nonfinite accumulated gradient')
                optimizer.step()
                updated = True
            else:
                before = scaler.get_scale()
                scaler.step(optimizer)
                scaler.update()
                updated = scaler.get_scale() >= before
            optimizer.zero_grad(set_to_none=True)
            if updated:
                updates += 1
                if ema is not None:
                    ema.update(model)
                if warmup is not None:
                    warmup.step()
            else:
                skipped += 1
        values = dist_utils.reduce_dict({
            'loss_detection': detection_loss.detach(), 'loss_uie': uie_loss.detach(),
            'loss_joint': total_loss.detach(), 'loss_uie_mse': mse.detach(),
            'loss_uie_vgg': vgg.detach(), 'loss_uie_ssim': structural.detach(),
            'loss_uie_region_mse': rmse.detach(), 'loss_uie_region_ssim': rssim.detach()})
        det_values = dist_utils.reduce_dict(detection)
        metrics.update(loss=values['loss_joint'], **det_values, **values)
        metrics.update(lr=optimizer.param_groups[0]['lr'], uie_lr=next(
            (g['lr'] for g in optimizer.param_groups if g.get('joint_uie')), optimizer.param_groups[0]['lr']))
        if writer and dist_utils.is_main_process() and global_step % 10 == 0:
            for key, value in {**det_values, **values}.items():
                writer.add_scalar(f'AblationJoint/{key}', value.item(), global_step)
    metrics.synchronize_between_processes()
    result = {k: v.global_avg for k, v in metrics.meters.items()}
    result.update(optimizer_updates=updates, skipped_optimizer_updates=skipped,
                  gradient_accumulation_steps=accumulation, physical_batches=total)
    print(f'Joint epoch updates={updates}, AMP-skipped={skipped}, physical batches={total}', flush=True)
    return result
