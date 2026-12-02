"""Detection training loop with isolated gradient accumulation support.

This module intentionally does not modify ``src/solver/det_engine.py``.  The
default experiment uses four physical batches of 8 as one optimizer batch of
32 so that a 100-epoch run has the same number of optimizer/EMA/warmup updates
as the existing physical-batch-32 run.
"""

import math
import sys

import numpy as np
import torch
from torch.cuda.amp.grad_scaler import GradScaler
from torch.utils.tensorboard import SummaryWriter

from src.misc import MetricLogger, SmoothedValue, dist_utils, save_samples
from src.optim import ModelEMA, Warmup


def train_one_epoch(
    model: torch.nn.Module,
    criterion: torch.nn.Module,
    data_loader,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    epoch: int,
    use_wandb: bool,
    max_norm: float = 0,
    gradient_accumulation_steps: int = 4,
    **kwargs,
):
    """Train with optimizer-step semantics matching a larger physical batch.

    Incomplete accumulation groups are deliberately ignored.  For DUO,
    len(loader)=833 at physical batch 8, so accumulation=4 consumes 832
    micro-batches (6656 images) and performs exactly 208 updates per epoch,
    matching drop_last=True at physical batch 32.
    """
    if not isinstance(gradient_accumulation_steps, int) or gradient_accumulation_steps < 1:
        raise ValueError("gradient_accumulation_steps must be a positive integer")

    if use_wandb:
        import wandb

    model.train()
    criterion.train()
    metric_logger = MetricLogger(delimiter="  ")
    metric_logger.add_meter("lr", SmoothedValue(window_size=1, fmt="{value:.6f}"))

    epochs = kwargs.get("epochs")
    header = "Epoch: [{}]".format(epoch) if epochs is None else "Epoch: [{}/{}]".format(epoch, epochs)
    print_freq = kwargs.get("print_freq", 10)
    writer: SummaryWriter = kwargs.get("writer")
    ema: ModelEMA = kwargs.get("ema")
    scaler: GradScaler = kwargs.get("scaler")
    lr_warmup_scheduler: Warmup = kwargs.get("lr_warmup_scheduler")
    output_dir = kwargs.get("output_dir")
    num_visualization_sample_batch = kwargs.get("num_visualization_sample_batch", 1)

    updates_per_epoch = len(data_loader) // gradient_accumulation_steps
    usable_micro_batches = updates_per_epoch * gradient_accumulation_steps
    if updates_per_epoch == 0:
        raise ValueError(
            f"data loader has {len(data_loader)} batches, fewer than accumulation "
            f"steps ({gradient_accumulation_steps})"
        )

    losses = []
    optimizer.zero_grad()

    for i, (samples, targets) in enumerate(metric_logger.log_every(data_loader, print_freq, header)):
        if i >= usable_micro_batches:
            break

        update_step = i // gradient_accumulation_steps
        global_step = epoch * updates_per_epoch + update_step
        metas = dict(
            epoch=epoch,
            step=update_step,
            global_step=global_step,
            epoch_step=updates_per_epoch,
        )

        if (
            i == 0
            and global_step < num_visualization_sample_batch
            and output_dir is not None
            and dist_utils.is_main_process()
        ):
            save_samples(samples, targets, output_dir, "train", normalized=True, box_fmt="cxcywh")

        samples = samples.to(device)
        targets = [
            {k: v.to(device) if isinstance(v, torch.Tensor) else v for k, v in target.items()}
            for target in targets
        ]
        should_step = (i + 1) % gradient_accumulation_steps == 0

        if scaler is not None:
            with torch.autocast(device_type=str(device), cache_enabled=True):
                outputs = model(samples, targets=targets)

            if torch.isnan(outputs["pred_boxes"]).any() or torch.isinf(outputs["pred_boxes"]).any():
                print(outputs["pred_boxes"])
                state = {}
                for key, value in model.state_dict().items():
                    state[key.replace("module.", "")] = value
                dist_utils.save_on_master({"model": state}, "./NaN.pth")

            with torch.autocast(device_type=str(device), enabled=False):
                loss_dict = criterion(outputs, targets, **metas)

            loss = sum(loss_dict.values())
            scaler.scale(loss / gradient_accumulation_steps).backward()

            if should_step:
                if max_norm > 0:
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm)
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad()
        else:
            outputs = model(samples, targets=targets)
            loss_dict = criterion(outputs, targets, **metas)
            loss = sum(loss_dict.values())
            (loss / gradient_accumulation_steps).backward()

            if should_step:
                if max_norm > 0:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm)
                optimizer.step()
                optimizer.zero_grad()

        if should_step:
            if ema is not None:
                ema.update(model)
            if lr_warmup_scheduler is not None:
                lr_warmup_scheduler.step()

        loss_dict_reduced = dist_utils.reduce_dict(loss_dict)
        loss_value = sum(loss_dict_reduced.values())
        losses.append(loss_value.detach().cpu().numpy())
        if not math.isfinite(loss_value):
            print("Loss is {}, stopping training".format(loss_value))
            print(loss_dict_reduced)
            sys.exit(1)

        metric_logger.update(loss=loss_value, **loss_dict_reduced)
        metric_logger.update(lr=optimizer.param_groups[0]["lr"])

        if writer and dist_utils.is_main_process() and should_step and global_step % 10 == 0:
            writer.add_scalar("Loss/total", loss_value.item(), global_step)
            for j, param_group in enumerate(optimizer.param_groups):
                writer.add_scalar(f"Lr/pg_{j}", param_group["lr"], global_step)
            for key, value in loss_dict_reduced.items():
                writer.add_scalar(f"Loss/{key}", value.item(), global_step)

    if use_wandb:
        wandb.log(
            {"lr": optimizer.param_groups[0]["lr"], "epoch": epoch, "train/loss": np.mean(losses)}
        )

    metric_logger.synchronize_between_processes()
    print("Averaged stats:", metric_logger)
    return {key: meter.global_avg for key, meter in metric_logger.meters.items()}
