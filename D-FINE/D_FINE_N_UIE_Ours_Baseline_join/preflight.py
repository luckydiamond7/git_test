"""Read-only data/config preflight; no torch import and no generated/fallback data."""
import argparse
import json
from pathlib import Path


def load_config(path):
    import yaml
    path = Path(path)
    data = yaml.safe_load(path.read_text(encoding='utf-8-sig'))
    merged = {}
    def merge(dst, src):
        for key, value in src.items():
            if isinstance(value, dict) and isinstance(dst.get(key), dict):
                merge(dst[key], value)
            else:
                dst[key] = value
    for include in data.get('__include__', []):
        merge(merged, load_config(path.parent / include))
    merge(merged, data)
    return merged


def check_detection(data, num_classes):
    from PIL import Image
    import numpy as np
    image_dir, region_dir = Path(data['img_folder']), Path(data['region_dir'])
    annotations = json.loads(Path(data['ann_file']).read_text(encoding='utf-8'))
    images = {item['id']: item for item in annotations['images']}
    if not images or len(images) != len(annotations['images']):
        raise ValueError('Empty images or duplicate image IDs')
    categories = {item['id'] for item in annotations['categories']}
    if categories != set(range(num_classes)):
        raise ValueError(f'Expected zero-based category IDs 0..{num_classes-1}, got {categories}')
    for ann in annotations['annotations']:
        if ann['image_id'] not in images or ann['category_id'] not in categories:
            raise ValueError(f'Invalid annotation reference: {ann}')
        if len(ann['bbox']) != 4 or min(ann['bbox'][2:]) <= 0:
            raise ValueError(f'Invalid annotation box: {ann}')
    for item in images.values():
        image_path = image_dir / item['file_name']
        metadata = json.loads((region_dir / 'regions' / (image_path.stem + '.json')).read_text())
        with Image.open(image_path) as image:
            size = image.size
        if size != (item['width'], item['height']) or size != (metadata['width'], metadata['height']):
            raise ValueError(f'Image/COCO/SAM size mismatch: {image_path}')
        with Image.open(region_dir / metadata['mask']) as mask:
            labels = np.array(mask, dtype=np.int64)
        valid = {0} | {region['id'] for region in metadata['regions']}
        if labels.shape != size[::-1] or not set(np.unique(labels)).issubset(valid) or not (labels > 0).any():
            raise ValueError(f'Invalid SAM mask: {image_path}')
    return dict(images=len(images), annotations=len(annotations['annotations']), categories=sorted(categories))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('-c', '--config', required=True)
    parser.add_argument('--resume')
    parser.add_argument('--uie-pretrained-checkpoint', default='/root/sqwu/D-FINE/UIE_Net2/outputs/SAMRegionEnhanceNet/best_psnr.pth')
    parser.add_argument('--uie-train-input', default='/root/sqwu/D-FINE/UIE_Net2/data/LSUI/train/input')
    parser.add_argument('--uie-train-target', default='/root/sqwu/D-FINE/UIE_Net2/data/LSUI/train/target')
    parser.add_argument('--uie-train-regions', default='/root/sqwu/D-FINE/UIE_Net2/data/LSUI/train/input-regions')
    args = parser.parse_args()
    cfg = load_config(args.config)
    required = ([Path(args.resume)] if args.resume else [
                Path(__file__).resolve().parents[1] / 'weights/dfine_n_coco.pth',
                Path(args.uie_pretrained_checkpoint)]) + [Path(args.uie_train_input),
                Path(args.uie_train_target), Path(args.uie_train_regions)]
    for split in ('train_dataloader', 'val_dataloader'):
        data = cfg[split]['dataset']
        required.extend(Path(data[key]) for key in ('img_folder', 'ann_file', 'region_dir'))
    missing = [str(path) for path in required if not path.exists()]
    if missing:
        raise FileNotFoundError('Missing required paths:\n' + '\n'.join(missing))
    report = {split: check_detection(cfg[split]['dataset'], cfg['num_classes'])
              for split in ('train_dataloader', 'val_dataloader')}
    # Use the actual paired dataset parser, including per-region RLE/image alignment checks.
    from enhancement_data import RegionDataset
    dataset = RegionDataset(args.uie_train_input, args.uie_train_target, args.uie_train_regions, 256)
    for index in range(len(dataset)):
        dataset[index]
    report['LSUI_pairs'] = len(dataset)
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
