"""Train the migrated FGDPA enhancer with UIE_Net's paired-image logic."""

import argparse
import os
import sys
from pathlib import Path

import torch
from torchvision.utils import save_image
from tqdm.auto import tqdm


UIE_ROOT = Path(__file__).resolve().parent
PROJECT_ROOT = UIE_ROOT.parent
MODEL_ROOT = UIE_ROOT / "model"
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
if str(MODEL_ROOT) not in sys.path:
    sys.path.insert(0, str(MODEL_ROOT))

from UIE_Net.dataset import build_paired_loader  # noqa: E402
from UIE_Net.losses import CombinedLoss  # noqa: E402
from uie import FGDRAUIENet, checkpoint_state_dict  # noqa: E402


def psnr(prediction, target, data_range=1.0):
    mse = torch.mean((prediction - target) ** 2)
    if mse == 0:
        return torch.tensor(float("inf"), device=prediction.device)
    return 10.0 * torch.log10(
        torch.as_tensor(data_range, device=prediction.device, dtype=prediction.dtype).square()
        / mse
    )


@torch.inference_mode()
def evaluate(model, loader, device, max_batches, preview_dir, epoch, preview_count):
    model.eval()
    total_psnr = 0.0
    batches = 0
    preview_saved = 0
    for index, (images, targets, names) in enumerate(tqdm(loader, desc="Validation")):
        if max_batches > 0 and index >= max_batches:
            break
        images = images.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)
        outputs = model(images).clamp(0.0, 1.0)
        total_psnr += psnr(outputs, targets).item()
        batches += 1

        if preview_saved < preview_count:
            epoch_dir = preview_dir / f"epoch_{epoch:04d}"
            epoch_dir.mkdir(parents=True, exist_ok=True)
            count = min(images.shape[0], preview_count - preview_saved)
            for sample_index in range(count):
                stem = Path(names[sample_index]).stem
                save_image(images[sample_index].cpu(), epoch_dir / f"{stem}_input.png", padding=0)
                save_image(outputs[sample_index].cpu(), epoch_dir / f"{stem}_enhanced.png", padding=0)
                save_image(targets[sample_index].cpu(), epoch_dir / f"{stem}_target.png", padding=0)
                preview_saved += 1
    if batches == 0:
        raise RuntimeError("No FGDPA validation batches were produced")
    return total_psnr / batches


def make_checkpoint(model, optimizer, epoch, best_psnr, identity_psnr, args):
    return {
        "state_dict": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "epoch": epoch,
        "best_psnr": best_psnr,
        "identity_psnr": identity_psnr,
        "model_config": model.model_config(),
        "training_config": vars(args),
    }


def train(args):
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable")
    if args.batch_size < 2:
        raise ValueError(
            "FGDPA training requires --batch-size >= 2 because its 1x1 channel "
            "attention contains BatchNorm"
        )

    train_loader = build_paired_loader(
        args.train_input,
        args.train_target,
        args.resize,
        args.batch_size,
        args.num_workers,
        shuffle=True,
    )
    val_loader = build_paired_loader(
        args.val_input,
        args.val_target,
        args.resize,
        1,
        args.num_workers,
        shuffle=False,
    )
    if args.resume and args.pretrained:
        raise ValueError("Use --resume or --pretrained, not both")
    model = FGDRAUIENet(
        channels=args.channels,
        rep_scale=args.rep_scale,
        fft_size=args.fft_size,
    ).to(device)
    criterion = CombinedLoss(device).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    start_epoch = 0
    best_psnr = float("-inf")
    identity_psnr = None

    if args.pretrained:
        pretrained = torch.load(args.pretrained, map_location="cpu")
        model.load_state_dict(checkpoint_state_dict(pretrained), strict=True)
        print(f"Loaded original FGDPA initialization: {args.pretrained}")

    if args.resume:
        checkpoint = torch.load(args.resume, map_location="cpu")
        expected = model.model_config()
        if checkpoint.get("model_config", expected) != expected:
            raise ValueError(
                f"Resume model config mismatch: {checkpoint.get('model_config')} != {expected}"
            )
        model.load_state_dict(checkpoint["state_dict"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        start_epoch = int(checkpoint["epoch"])
        best_psnr = float(checkpoint.get("best_psnr", best_psnr))
        identity_psnr = checkpoint.get("identity_psnr")
        print(f"Resumed FGDPA-UIE training from completed epoch {start_epoch}")

    snapshots = Path(args.output_dir)
    snapshots.mkdir(parents=True, exist_ok=True)
    preview_dir = snapshots / "previews"
    print(f"Device: {device}")
    print(f"FGDPA config: {model.model_config()}")
    print(f"Train / validation images: {len(train_loader.dataset)} / {len(val_loader.dataset)}")
    print(f"Trainable parameters: {sum(p.numel() for p in model.parameters()):,}")

    if start_epoch == 0:
        identity_psnr = evaluate(
            model,
            val_loader,
            device,
            args.max_val_batches,
            preview_dir,
            epoch=0,
            preview_count=args.preview_count,
        )
        best_psnr = identity_psnr
        baseline_line = f"Initial model PSNR baseline: {identity_psnr:.4f} dB"
        print(baseline_line)
        with (snapshots / "train_log.txt").open("a") as file:
            file.write(baseline_line + "\n")

    for epoch_index in range(start_epoch, args.epochs):
        epoch = epoch_index + 1
        if epoch_index > 1 and epoch_index % args.step_size == 0:
            for group in optimizer.param_groups:
                group["lr"] *= args.lr_gamma

        model.train()
        totals = {"total": 0.0, "mse": 0.0, "vgg": 0.0, "ssim": 0.0}
        batches = 0
        for batch_index, (images, targets, _) in enumerate(
            tqdm(train_loader, desc=f"FGDPA UIE train {epoch}/{args.epochs}")
        ):
            if args.max_train_batches > 0 and batch_index >= args.max_train_batches:
                break
            images = images.to(device, non_blocking=True)
            targets = targets.to(device, non_blocking=True)
            if images.shape[0] < 2:
                print("Skipping a singleton training batch required by FGDPA BatchNorm")
                continue
            optimizer.zero_grad(set_to_none=True)
            outputs = model(images)
            loss, mse_loss, vgg_loss, ssim_loss = criterion(outputs, targets)
            loss.backward()
            if args.clip_grad_norm > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), args.clip_grad_norm)
            optimizer.step()
            totals["total"] += loss.item()
            totals["mse"] += mse_loss.item()
            totals["vgg"] += vgg_loss.item()
            totals["ssim"] += ssim_loss.item()
            batches += 1
        if batches == 0:
            raise RuntimeError("No FGDPA training batches were produced")
        averages = {key: value / batches for key, value in totals.items()}

        validation_psnr = evaluate(
            model,
            val_loader,
            device,
            args.max_val_batches,
            preview_dir,
            epoch,
            args.preview_count,
        )
        improved = validation_psnr > best_psnr
        if improved:
            best_psnr = validation_psnr
        state = make_checkpoint(model, optimizer, epoch, best_psnr, identity_psnr, args)
        torch.save(state, snapshots / "last.pth")
        if improved:
            torch.save(state, snapshots / "best_psnr.pth")
            torch.save(state, snapshots / f"FGDPA_epoch_{epoch:03d}.pth")
            if args.save_slim:
                slim_model = model.eval().slim()
                slim_state = dict(state)
                slim_state["state_dict"] = slim_model.state_dict()
                slim_state["model_config"] = slim_model.model_config()
                torch.save(slim_state, snapshots / "best_psnr_slim.pth")
                model.train()

        log_line = (
            f"epoch={epoch}, lr={optimizer.param_groups[0]['lr']:.8g}, "
            f"loss={averages['total']:.6f}, mse={averages['mse']:.6f}, "
            f"vgg={averages['vgg']:.6f}, ssim_loss={averages['ssim']:.6f}, "
            f"psnr={validation_psnr:.4f}, best_psnr={best_psnr:.4f}, saved_best={improved}"
        )
        print(log_line)
        with (snapshots / "train_log.txt").open("a") as file:
            file.write(log_line + "\n")


def parse_args():
    data_root = UIE_ROOT / "data" / "UJED"
    parser = argparse.ArgumentParser(
        description="Train migrated FGDPA with UIE_Net data/loss/checkpoint logic"
    )
    parser.add_argument("--train-input", default=str(data_root / "train" / "input"))
    parser.add_argument("--train-target", default=str(data_root / "train" / "target"))
    parser.add_argument("--val-input", default=str(data_root / "test" / "input"))
    parser.add_argument("--val-target", default=str(data_root / "test" / "target"))
    parser.add_argument("--output-dir", default=str(UIE_ROOT / "snapshots_fgdpa"))
    parser.add_argument("--resume")
    parser.add_argument(
        "--pretrained",
        help="Optional original FGDPA model_best.pkl used only for initialization",
    )
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--resize", type=int, default=256)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--step-size", type=int, default=50)
    parser.add_argument("--lr-gamma", type=float, default=0.7)
    parser.add_argument("--clip-grad-norm", type=float, default=1.0)
    parser.add_argument("--channels", type=int, default=12)
    parser.add_argument("--rep-scale", type=int, default=4)
    parser.add_argument("--fft-size", type=int, default=32)
    parser.add_argument(
        "--save-slim", action=argparse.BooleanOptionalAction, default=True
    )
    parser.add_argument("--preview-count", type=int, default=4)
    parser.add_argument("--max-train-batches", type=int, default=0)
    parser.add_argument("--max-val-batches", type=int, default=0)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    return parser.parse_args()


if __name__ == "__main__":
    os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
    train(parse_args())
