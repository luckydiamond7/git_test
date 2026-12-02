"""Train / test / audit the lightweight SAM-region enhancement model."""
import argparse
import csv
import json
import random
import sys
from pathlib import Path
import numpy as np
from PIL import Image
import torch
from torch.utils.data import Dataset, DataLoader

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / 'model'))
from sam_region_enhance_net import SAMRegionEnhanceNet
from sam_region_losses import RegionLoss
from losses import CombinedLoss, ssim


class RegionDataset(Dataset):
    def __init__(self, split, resize, augment=False):
        self.split, self.resize, self.augment = Path(split), resize, augment
        self.files = sorted(p for p in (self.split / 'input').iterdir()
                            if p.suffix.lower() in {'.png', '.jpg', '.jpeg', '.bmp', '.tif', '.tiff'})
        if not self.files:
            raise ValueError(f'No input images: {self.split}')
        for p in self.files:
            for required in [self.split / 'target' / p.name,
                             self.split / 'input-regions/regions' / (p.stem + '.json')]:
                if not required.is_file():
                    raise FileNotFoundError(required)
        self.checked = set()

    def __len__(self):
        return len(self.files)

    def __getitem__(self, index):
        p = self.files[index]
        metadata = json.loads((self.split / 'input-regions/regions' / (p.stem + '.json')).read_text())
        mask_path = self.split / 'input-regions' / metadata['mask']
        image = Image.open(p).convert('RGB')
        target = Image.open(self.split / 'target' / p.name).convert('RGB')
        labels = np.array(Image.open(mask_path), dtype=np.int64)
        if image.size != target.size or labels.shape != (image.height, image.width):
            raise ValueError(f'Input/target/mask dimensions disagree: {p}')
        if metadata['width'] != image.width or metadata['height'] != image.height:
            raise ValueError(f'JSON dimensions disagree: {p}')
        # Verify RLE against the indexed mask once per image per worker.
        if index not in self.checked:
            valid_ids = {0}
            for region in metadata['regions']:
                valid_ids.add(region['id'])
                rle = region['segmentation_rle']
                counts = np.asarray(rle['counts'], dtype=np.int64)
                if rle['size'] != list(labels.shape) or (counts < 0).any() or counts.sum() != labels.size:
                    raise ValueError(f'Invalid JSON RLE: {p}')
                decoded = np.repeat(np.arange(len(counts)) % 2, counts).reshape(labels.shape, order='F')
                if not np.array_equal(decoded.astype(bool), labels == region['id']):
                    raise ValueError(f'JSON RLE / indexed mask mismatch: {p}')
            if not set(np.unique(labels)).issubset(valid_ids):
                raise ValueError(f'Unknown mask id: {p}')
            self.checked.add(index)
        if self.resize:
            image = image.resize((self.resize, self.resize), Image.Resampling.BILINEAR)
            target = target.resize(image.size, Image.Resampling.BILINEAR)
            labels = np.array(Image.fromarray(labels.astype(np.int32)).resize(image.size, Image.Resampling.NEAREST))
        # Compact IDs; numbers encode membership, never ordinal semantic values.
        _, inverse = np.unique(labels, return_inverse=True)
        # Preserve 0 as background even if it is absent from a particular image.
        labels = inverse.reshape(labels.shape) + int(not (labels == 0).any())
        x = np.array(image, dtype=np.float32) / 255
        y = np.array(target, dtype=np.float32) / 255
        if self.augment:
            if random.random() < .5:
                x, y, labels = x[:, ::-1], y[:, ::-1], labels[:, ::-1]
            if random.random() < .5:
                x, y, labels = x[::-1], y[::-1], labels[::-1]
            k = random.randrange(4)
            x, y, labels = np.rot90(x, k), np.rot90(y, k), np.rot90(labels, k)
        return torch.from_numpy(x.copy()).permute(2, 0, 1), torch.from_numpy(y.copy()).permute(2, 0, 1), torch.from_numpy(labels.copy()).long(), p.name


def save_rgb(tensor, path):
    pixels = tensor.detach().clamp(0, 1).mul(255).round().byte().permute(1, 2, 0).cpu().numpy()
    Image.fromarray(pixels).save(path)


@torch.no_grad()
def evaluate(model, loader, device, limit=0, output=None,
             preview_dir=None, epoch=0, preview_count=4):
    model.eval()
    metrics = []
    preview_saved = 0
    if output:
        Path(output).mkdir(parents=True, exist_ok=True)
    for i, (x, y, labels, names) in enumerate(loader):
        if limit and i >= limit:
            break
        x, y, labels = x.to(device), y.to(device), labels.to(device)
        prediction = model(x, labels).clamp(0, 1)
        psnr = -10 * torch.log10((prediction - y).square().mean((1, 2, 3)).clamp_min(1e-12))
        structural = ssim(prediction, y, size_average=False)
        metrics.extend(zip(psnr.cpu().tolist(), structural.cpu().tolist()))
        if output:
            for image, name in zip(prediction, names):
                save_rgb(image, Path(output) / (Path(name).stem + '.png'))
        if preview_dir is not None and preview_saved < preview_count:
            epoch_dir = Path(preview_dir) / f'epoch_{epoch:04d}'
            epoch_dir.mkdir(parents=True, exist_ok=True)
            count = min(len(names), preview_count - preview_saved)
            for sample in range(count):
                stem = Path(names[sample]).stem
                save_rgb(x[sample], epoch_dir / f'{stem}_input.png')
                save_rgb(prediction[sample], epoch_dir / f'{stem}_enhanced.png')
                save_rgb(y[sample], epoch_dir / f'{stem}_target.png')
                preview_saved += 1
    if not metrics:
        raise ValueError('No evaluation samples')
    return {'psnr': float(np.mean([v[0] for v in metrics])),
            'ssim': float(np.mean([v[1] for v in metrics])), 'images': len(metrics)}


def log_line(output, message):
    print(message, flush=True)
    with (output / 'train_log.txt').open('a') as file:
        file.write(message + '\n')


def checkpoint(model, optimizer, scheduler, epoch, best, initial, args):
    return dict(state_dict=model.state_dict(), optimizer=optimizer.state_dict(),
                scheduler=scheduler.state_dict(), epoch=epoch, best_psnr=best,
                initial_psnr=initial, config=vars(args), training_config=vars(args),
                model_config={'width': model.width, 'type': 'SAMRegionEnhanceNet'})


def audit(model, device, resize):
    if resize <= 0:
        raise ValueError('audit requires a positive resize')
    model.eval()
    x = torch.rand(1, 3, resize, resize, device=device)
    labels = torch.arange(resize, device=device)[None, :, None].expand(1, resize, resize) * 32 // resize + 1
    macs = [0]
    handles = []
    def hook(module, inputs, output):
        macs[0] += output.numel() * (module.in_channels // module.groups) * int(np.prod(module.kernel_size))
    for module in model.modules():
        if isinstance(module, (torch.nn.Conv1d, torch.nn.Conv2d)):
            handles.append(module.register_forward_hook(hook))
    with torch.no_grad():
        prediction = model(x, labels)
    for handle in handles:
        handle.remove()
    # Explicit conservative reserve for norm, gate, pooling/scatter/gather,
    # interpolation, affine transforms and residual arithmetic (not convolutions).
    pixels = resize ** 2
    element_ops = sum(pixels // (4 ** level) * channel * 100 * blocks
                      for level, channel, blocks in [(0, model.width, 2), (1, model.width * 2, 4), (2, model.width * 4, 4)])
    element_ops += pixels * 200
    params = sum(p.numel() for p in model.parameters())
    result = {'parameters': params, 'conv_MACs': macs[0], 'conv_FLOPs_2MAC': 2 * macs[0],
              'nonconv_conservative_budget': element_ops,
              'total_FLOPs_budget': 2 * macs[0] + element_ops, 'size': resize, 'regions': 32}
    assert params <= 700000 and result['total_FLOPs_budget'] <= 1e9, result
    # Membership permutation must not change output, even after nonzero conditioning.
    torch.nn.init.normal_(model.region_mlp[-1].weight, std=.01)
    with torch.no_grad():
        discrepancy = (model(x, labels) - model(x, 33 - labels)).abs().max().item()
    assert discrepancy < 1e-5, discrepancy
    criterion = RegionLoss()
    zero, _, _ = criterion(x, x, labels)
    assert abs(zero.item()) < 1e-5, zero.item()
    p = (x * .9).detach().requires_grad_(True)
    loss, _, _ = criterion(p, x, labels)
    loss.backward()
    assert torch.isfinite(p.grad).all()
    result.update(region_permutation_max_error=discrepancy, identity_region_loss=zero.item(),
                  finite_region_gradients=True)
    print(json.dumps(result, indent=2), flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--mode', choices=['train', 'test', 'audit'], default='train')
    p.add_argument('--data-root', default=str(ROOT / 'data/LSUI'))
    p.add_argument('--output-dir', default=str(ROOT / 'outputs/SAMRegionEnhanceNet'))
    p.add_argument('--checkpoint')
    p.add_argument('--resume')
    p.add_argument('--epochs', type=int, default=100)
    p.add_argument('--batch-size', type=int, default=8)
    p.add_argument('--resize', type=int, default=256)
    p.add_argument('--num-workers', type=int, default=4)
    p.add_argument('--lr', type=float, default=2e-4)
    p.add_argument('--region-weight', type=float, default=.2)
    p.add_argument('--vgg-weight', type=float, default=1.)
    p.add_argument('--max-train-batches', type=int, default=0)
    p.add_argument('--max-val-batches', type=int, default=0)
    p.add_argument('--preview-count', type=int, default=4)
    p.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    p.add_argument('--seed', type=int, default=42)
    args = p.parse_args()
    if args.epochs < 1 or args.region_weight < 0 or args.vgg_weight < 0 or args.preview_count < 0:
        p.error('epochs must be positive; loss weights and preview-count must be nonnegative')
    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    torch.set_num_threads(4)
    device = torch.device(args.device)
    model = SAMRegionEnhanceNet().to(device)
    if args.mode == 'audit':
        audit(model, device, args.resize)
        return
    if args.checkpoint and args.mode == 'train':
        p.error('Use --resume to resume training; --checkpoint is for test only')
    start, best = 0, -float('inf')
    initial_psnr = None
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=50, gamma=.7)
    if args.resume or args.checkpoint:
        state = torch.load(args.resume or args.checkpoint, map_location=device, weights_only=False)
        model.load_state_dict(state['state_dict'], strict=True)
        if args.resume:
            optimizer.load_state_dict(state['optimizer'])
            scheduler.load_state_dict(state['scheduler'])
            start, best = state['epoch'], state['best_psnr']
            initial_psnr = state.get('initial_psnr')
            old = state['config']
            for key in ['resize', 'region_weight', 'vgg_weight']:
                if old[key] != vars(args)[key]:
                    p.error(f'Resume configuration mismatch: {key}')
    elif args.mode == 'test':
        p.error('--checkpoint is required for test')
    val = DataLoader(RegionDataset(Path(args.data_root) / 'test', args.resize), batch_size=1,
                     num_workers=args.num_workers, pin_memory=True)
    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    if args.mode == 'test':
        result = evaluate(model, val, device, args.max_val_batches, output)
        (output / 'metrics.json').write_text(json.dumps(result, indent=2))
        print(json.dumps(result), flush=True)
        return
    if not args.resize:
        p.error('Use fixed resize for batched training')
    train = DataLoader(RegionDataset(Path(args.data_root) / 'train', args.resize, augment=True),
                       batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers, pin_memory=True)
    global_loss = CombinedLoss(device).to(device)
    # Frozen VGG stays in eval mode (no BN running-stat updates).
    global_loss.eval()
    regional_loss = RegionLoss()
    initial = evaluate(model, val, device, args.max_val_batches,
                       preview_dir=output / 'previews', epoch=start, preview_count=args.preview_count)
    if not args.resume:
        initial_psnr = initial['psnr']
        best = initial_psnr
        # Preserve the true best even if subsequent training never improves initialization.
        torch.save(checkpoint(model, optimizer, scheduler, 0, best, initial_psnr, args),
                   output / 'best_psnr.pth')
    log_line(output, f"{'RESUME' if args.resume else 'INITIAL'} epoch={start}, "
             f"psnr={initial['psnr']:.4f}, ssim={initial['ssim']:.6f}, best_psnr={best:.4f}")
    (output / 'config.json').write_text(json.dumps(vars(args), indent=2))
    for epoch in range(start, args.epochs):
        model.train()
        used_lr = optimizer.param_groups[0]['lr']
        totals = []
        weight = args.region_weight * min(1., (epoch + 1) / 10.)
        for i, (x, y, labels, _) in enumerate(train):
            if args.max_train_batches and i >= args.max_train_batches:
                break
            x, y, labels = x.to(device), y.to(device), labels.to(device)
            optimizer.zero_grad(set_to_none=True)
            prediction = model(x, labels)
            _, mse, vgg, structural = global_loss(prediction, y)
            region, rmse, rssim = regional_loss(prediction, y, labels)
            loss = mse + structural + args.vgg_weight * vgg + weight * region
            if not torch.isfinite(loss):
                raise FloatingPointError('Nonfinite training loss')
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
            optimizer.step()
            totals.append([v.item() for v in [loss, mse, structural, vgg, rmse, rssim]])
        if not totals:
            raise RuntimeError('No training batches were produced')
        scheduler.step()
        metrics = evaluate(model, val, device, args.max_val_batches,
                           preview_dir=output / 'previews', epoch=epoch + 1, preview_count=args.preview_count)
        improved = metrics['psnr'] > best
        best = max(best, metrics['psnr'])
        record = dict(epoch=epoch + 1, lr=used_lr, next_lr=optimizer.param_groups[0]['lr'],
                      best_psnr=best, saved_best=improved, region_weight=weight,
                      losses=dict(zip(['total', 'global_mse', 'global_ssim', 'vgg', 'region_mse', 'region_ssim'], np.mean(totals, 0).tolist())), **metrics)
        losses = record['losses']
        line = (f"epoch={epoch + 1}, lr={used_lr:.8g}, loss={losses['total']:.6f}, "
                f"mse={losses['global_mse']:.6f}, vgg={losses['vgg']:.6f}, "
                f"ssim_loss={losses['global_ssim']:.6f}, region_mse={losses['region_mse']:.6f}, "
                f"region_ssim_loss={losses['region_ssim']:.6f}, region_weight={weight:.4f}, "
                f"psnr={metrics['psnr']:.4f}, ssim={metrics['ssim']:.6f}, "
                f"best_psnr={best:.4f}, saved_best={improved}")
        log_line(output, line)
        with (output / 'history.jsonl').open('a') as f:
            f.write(json.dumps(record) + '\n')
        csv_path = output / 'train_metrics.csv'
        flat = {key: value for key, value in record.items() if key != 'losses'}
        flat.update(losses)
        needs_header = not csv_path.exists() or csv_path.stat().st_size == 0
        with csv_path.open('a', newline='') as file:
            writer = csv.DictWriter(file, fieldnames=list(flat))
            if needs_header:
                writer.writeheader()
            writer.writerow(flat)
        state = checkpoint(model, optimizer, scheduler, epoch + 1, best, initial_psnr, args)
        torch.save(state, output / 'last.pth')
        if improved:
            torch.save(state, output / 'best_psnr.pth')
            torch.save(state, output / f'SAMRegionEnhanceNet_epoch_{epoch + 1:03d}.pth')


if __name__ == '__main__':
    main()
