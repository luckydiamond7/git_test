"""Rank DUO validation images against COCO ground truth and render top-K triplets.

Judgement is based only on the dataset's COCO annotations: for every image the
script matches predictions to GT (class-aware, IoU threshold), computes TP/FP/FN
and F1 for both models, and sorts by the F1 gain of Ours_6 over the baseline.

The two visualization folders are used for two things only:

* to build the image-name intersection (98 images at the time of writing);
* as the Baseline / Ours_6 panels of the output comparison images.

The GT panel is rendered from the COCO annotations, so no pre-rendered GT folder
is required.  If an image exists in the Baseline folder but not in the Ours_6
folder, it is reported in ``missing_in_ours.txt`` and skipped.

Run from the D-FINE repository root on the machine that has the checkpoints:

    python tools/rank_duo_candidates.py --top-k 20

Outputs (all under output/duo_candidate_review/<timestamp>/):
    duo_candidate_ranking.csv       full per-image ranking
    candidates/001_<name>.jpg       top-K triplets (GT | Baseline | Ours_6)
    candidates_index.csv
    missing_in_ours.txt
    skipped.txt

Every run gets its own timestamped sub-directory, so repeated runs never
overwrite previous candidate images.
"""

from __future__ import annotations

import argparse
import csv
import importlib
import json
import sys
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}
COLORS = [(255, 64, 64), (64, 220, 96), (64, 160, 255), (255, 190, 48),
          (210, 80, 255), (64, 230, 220)]


def resolve(path: str | Path) -> Path:
    path = Path(path).expanduser()
    return path if path.is_absolute() else ROOT / path


def sort_key(name: str):
    stem = Path(name).stem
    return (0, int(stem)) if stem.isdigit() else (1, name)


def list_images(directory: Path) -> list[str]:
    return sorted(
        (p.name for p in directory.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES),
        key=sort_key,
    )


def load_annotations(path: Path):
    with path.open(encoding="utf-8") as handle:
        data = json.load(handle)
    by_file = {str(image["file_name"]): int(image["id"]) for image in data["images"]}
    by_image: dict[int, list[dict]] = {}
    for ann in data["annotations"]:
        by_image.setdefault(int(ann["image_id"]), []).append(ann)
    categories = {int(item["id"]): str(item["name"]) for item in data["categories"]}
    return by_file, by_image, categories


def iou_one_to_many(box, boxes):
    import numpy as np

    if len(boxes) == 0:
        return np.zeros((0,), dtype=np.float32)
    boxes = np.asarray(boxes, dtype=np.float32)
    x1 = np.maximum(box[0], boxes[:, 0])
    y1 = np.maximum(box[1], boxes[:, 1])
    x2 = np.minimum(box[2], boxes[:, 2])
    y2 = np.minimum(box[3], boxes[:, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    area_a = max(0.0, float(box[2] - box[0])) * max(0.0, float(box[3] - box[1]))
    area_b = np.clip(boxes[:, 2] - boxes[:, 0], 0, None) * np.clip(boxes[:, 3] - boxes[:, 1], 0, None)
    union = area_a + area_b - inter
    return np.divide(inter, union, out=np.zeros_like(inter), where=union > 0)


def per_image_counts(labels, boxes, scores, gt_labels, gt_boxes, threshold, iou_threshold, max_dets):
    """Class-aware greedy matching against COCO GT, returning TP/FP/FN and F1."""
    import numpy as np

    keep = scores >= threshold
    labels = labels[keep]
    boxes = boxes[keep]
    scores = scores[keep]
    order = np.argsort(-scores)
    if max_dets > 0:
        order = order[:max_dets]
    labels = labels[order]
    boxes = boxes[order]

    gt_labels = np.asarray(gt_labels, dtype=np.int64)
    gt_boxes = np.asarray(gt_boxes, dtype=np.float32).reshape(-1, 4)
    used = np.zeros(len(gt_boxes), dtype=bool)
    tp = 0

    for idx in range(len(labels)):
        label = int(labels[idx])
        candidates = np.where((gt_labels == label) & (~used))[0]
        if len(candidates) == 0:
            continue
        ious = iou_one_to_many(boxes[idx], gt_boxes[candidates])
        best = int(np.argmax(ious))
        if float(ious[best]) >= iou_threshold:
            tp += 1
            used[candidates[best]] = True

    fp = int(len(labels) - tp)
    fn = int(len(gt_boxes) - tp)
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) else 0.0
    return tp, fp, fn, precision, recall, f1


def run_ours(args, device, torch, np, Image):
    module = importlib.import_module("D_FINE_N_UIE_Ours_6.visualize_results")
    build_args = SimpleNamespace(
        config=args.ours_config,
        checkpoint=args.ours_checkpoint,
        size=None,
        state="ema",
    )
    model, postprocessor, size, _, _ = module.build_model(build_args, device, torch)
    return module, model, postprocessor, size


def run_baseline(args, device):
    module = importlib.import_module("D_FINE_N_Baseline.visualize_detections")
    build_args = SimpleNamespace(
        config=args.baseline_config,
        checkpoint=args.baseline_checkpoint,
        uie_checkpoint=None,
        pecga_ranks=[8, 20, 22, 48],
        pecga_groups=2,
    )
    model, postprocessor, size, _ = module.build_model(build_args, device)
    return module, model, postprocessor, size


def load_tensor(path, size, device, torch, np, Image):
    with Image.open(path) as source:
        original = source.convert("RGB")
    width, height = original.size
    array = np.asarray(
        original.resize((size[1], size[0]), Image.Resampling.BILINEAR), dtype=np.float32
    ).copy()
    sample = torch.from_numpy(array).permute(2, 0, 1).unsqueeze(0).to(device) / 255.0
    return sample, width, height


def unpack(module, result):
    labels, boxes, scores = module.unpack_result(result)
    labels = labels[0] if labels.ndim == 2 else labels
    boxes = boxes[0] if boxes.ndim == 3 else boxes
    scores = scores[0] if scores.ndim == 2 else scores
    return labels.detach().cpu().numpy(), boxes.detach().cpu().numpy(), scores.detach().cpu().numpy()


def get_font(ImageFont, size):
    for path in (
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/liberation2/LiberationSans-Regular.ttf",
    ):
        if Path(path).is_file():
            return ImageFont.truetype(path, size)
    return ImageFont.load_default()


def render_gt_panel(image_path: Path, annotations, categories, panel_width: int, Image, ImageDraw, ImageFont):
    """Render COCO GT boxes on the original image, scaled to panel_width."""
    with Image.open(image_path) as source:
        image = source.convert("RGB")
    width, height = image.size
    panel_height = max(1, round(height * panel_width / width))
    image = image.resize((panel_width, panel_height), Image.Resampling.LANCZOS)
    sx, sy = panel_width / width, panel_height / height

    draw = ImageDraw.Draw(image)
    line_width = max(2, round(min(panel_width, panel_height) / 320))
    font = get_font(ImageFont, max(14, round(min(panel_width, panel_height) / 40)))
    for ann in annotations:
        x, y, w, h = [float(v) for v in ann["bbox"]]
        if w <= 0 or h <= 0:
            continue
        x1, y1 = x * sx, y * sy
        x2, y2 = min(panel_width - 1, (x + w) * sx), min(panel_height - 1, (y + h) * sy)
        x1, y1 = max(0.0, x1), max(0.0, y1)
        if x2 <= x1 or y2 <= y1:
            continue
        category = int(ann["category_id"])
        color = COLORS[category % len(COLORS)]
        draw.rectangle((x1, y1, x2, y2), outline=color, width=line_width)
        name = categories.get(category, f"class_{category}")
        text = f"GT {name}"
        bounds = draw.textbbox((0, 0), text, font=font)
        text_w, text_h = bounds[2] - bounds[0] + 8, bounds[3] - bounds[1] + 6
        tx = int(max(0, min(panel_width - text_w, x1)))
        ty = int(max(0, y1 - text_h))
        draw.rectangle((tx, ty, tx + text_w, ty + text_h), fill=color)
        draw.text((tx + 4 - bounds[0], ty + 3 - bounds[1]), text, fill="black", font=font)
    return image


def read_panel(path: Path, panel_width: int, Image):
    with Image.open(path) as source:
        image = source.convert("RGB")
    width, height = image.size
    panel_height = max(1, round(height * panel_width / width))
    return image.resize((panel_width, panel_height), Image.Resampling.LANCZOS)


def compose_triplet(panels, titles, filename, layout, panel_width, Image, ImageDraw, ImageFont):
    """Compose GT / Baseline / Ours_6 panels into one JPEG-ready image."""
    label_h = 30
    width = max(p.width for p in panels)
    height = max(p.height for p in panels)
    font = get_font(ImageFont, 20)

    if layout == "horizontal":
        canvas = Image.new("RGB", (width * len(panels), height + label_h), "white")
        draw = ImageDraw.Draw(canvas)
        for index, (panel, title) in enumerate(zip(panels, titles)):
            x = index * width
            draw.text((x + 8, 5), title, fill="black", font=font)
            canvas.paste(panel, (x, label_h))
    else:
        canvas = Image.new("RGB", (width, height * len(panels) + label_h * len(panels)), "white")
        draw = ImageDraw.Draw(canvas)
        y = 0
        for panel, title in zip(panels, titles):
            draw.text((8, y + 5), title, fill="black", font=font)
            y += label_h
            canvas.paste(panel, (0, y))
            y += panel.height
    return canvas


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--ours-config", default="D_FINE_N_UIE_Ours_6/dfine_hgnetv2_n_duo.yml")
    parser.add_argument("--ours-checkpoint", default="output/D_FINE_N_UIE_Ours_6_DUO/best_stg2.pth")
    parser.add_argument(
        "--baseline-config", default="D_FINE_N_Baseline/dfine_hgnetv2_n_duo_baseline.yml"
    )
    parser.add_argument(
        "--baseline-checkpoint", default="output/D_FINE_N_Baseline_duo/best_stg2.pth"
    )
    parser.add_argument("--images", default="data/DUO/images/val", help="Original image directory")
    parser.add_argument(
        "--annotations", default="data/DUO/annotations/instances_val_zero_based.json"
    )
    parser.add_argument("--sam-dir", default="data/DUO/images/val-regions")
    parser.add_argument(
        "--ours-vis", default="output/D_FINE_N_UIE_Ours_6_DUO_visualization",
        help="Ours_6 visualization folder; used for the name intersection and panels",
    )
    parser.add_argument(
        "--baseline-vis", default="output/D_FINE_N_Baseline_duo_visualization",
        help="Baseline visualization folder; used for the name intersection and panels",
    )
    parser.add_argument(
        "--output-root", default="output/duo_candidate_review",
        help="Dedicated root; each run creates a unique timestamped sub-directory",
    )
    parser.add_argument(
        "--run-name", default="",
        help="Optional run sub-directory name; defaults to YYYYmmdd_HHMMSS",
    )
    parser.add_argument("--layout", choices=["vertical", "horizontal"], default="vertical")
    parser.add_argument("--panel-width", type=int, default=1000, help="Width of each panel in pixels")
    parser.add_argument("--threshold", type=float, default=0.4)
    parser.add_argument("--iou", type=float, default=0.5)
    parser.add_argument("--max-dets", type=int, default=100, help="0 keeps all predictions")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--use-amp", action="store_true")
    parser.add_argument("--top-k", type=int, default=20)
    parser.add_argument("--limit", type=int, default=0)
    args = parser.parse_args()

    import numpy as np
    import torch
    import torch.nn.functional as F
    from PIL import Image, ImageDraw, ImageFont

    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable; pass --device cpu to run on CPU")

    output_root = resolve(args.output_root)
    stamp = args.run_name.strip() or datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = output_root / stamp
    suffix = 1
    while run_dir.exists():
        run_dir = output_root / f"{stamp}_{suffix:02d}"
        suffix += 1
    run_dir.mkdir(parents=True, exist_ok=False)
    candidate_dir = run_dir / "candidates"
    candidate_dir.mkdir()
    output_root.mkdir(parents=True, exist_ok=True)
    (output_root / "latest_run.txt").write_text(str(run_dir) + "\n", encoding="utf-8")
    print(f"Run directory: {run_dir}")

    ours_dir = resolve(args.ours_vis)
    base_dir = resolve(args.baseline_vis)
    missing_in_ours = []
    have_vis = ours_dir.is_dir() and base_dir.is_dir()
    if have_vis:
        ours_names = set(list_images(ours_dir))
        base_names = set(list_images(base_dir))
        names = sorted(ours_names & base_names, key=sort_key)
        missing_in_ours = sorted(base_names - ours_names, key=sort_key)
        print(f"Common images in both visualization folders: {len(names)}")
        if missing_in_ours:
            print(f"Images in Baseline but missing from Ours_6: {len(missing_in_ours)} (will be skipped)")
    else:
        names = list_images(resolve(args.images))
        print(f"Visualization folders not found; using {len(names)} images from {args.images}")
    if args.limit:
        names = names[: args.limit]
    if not names:
        raise SystemExit("No images to evaluate")

    image_dir = resolve(args.images)
    by_file, by_image, categories = load_annotations(resolve(args.annotations))
    sam_dir = resolve(args.sam_dir) if args.sam_dir else None

    print("Loading Ours_6...")
    ours_module, ours_model, ours_post, ours_size = run_ours(args, device, torch, np, Image)
    print("Loading baseline...")
    base_module, base_model, base_post, base_size = run_baseline(args, device)

    rows = []
    skipped = []
    with torch.inference_mode():
        for index, name in enumerate(names, 1):
            path = image_dir / name
            if not path.is_file():
                skipped.append((name, "missing original image"))
                continue
            if not (base_dir / name).is_file():
                skipped.append((name, "missing baseline visualization"))
                continue
            if not (ours_dir / name).is_file():
                skipped.append((name, "missing Ours_6 visualization"))
                continue
            image_id = by_file.get(name)
            if image_id is None:
                skipped.append((name, "no annotation entry"))
                continue
            anns = by_image.get(image_id, [])
            gt_labels = [int(a["category_id"]) for a in anns]
            gt_boxes = [
                [float(a["bbox"][0]), float(a["bbox"][1]),
                 float(a["bbox"][0]) + float(a["bbox"][2]),
                 float(a["bbox"][1]) + float(a["bbox"][3])]
                for a in anns
            ]

            try:
                sample, width, height = load_tensor(path, ours_size, device, torch, np, Image)
                regions = ours_module.load_sam_labels(path, sam_dir, (width, height), torch, np, Image)
                regions = F.interpolate(
                    regions[None, None].float(), size=ours_size, mode="nearest"
                )[:, 0].long().to(device)
                with torch.autocast(device_type=device.type, enabled=False):
                    enhanced = ours_model.enhancer(sample.float(), regions).clamp(0.0, 1.0)
                with torch.autocast(
                    device_type=device.type, enabled=args.use_amp and device.type == "cuda"
                ):
                    ours_out = ours_model.detector(enhanced)
                ours_result = ours_post(ours_out, torch.tensor([[width, height]], device=device))
                o_lab, o_box, o_score = unpack(ours_module, ours_result)

                sample_b, width_b, height_b = load_tensor(path, base_size, device, torch, np, Image)
                with torch.autocast(
                    device_type=device.type, enabled=args.use_amp and device.type == "cuda"
                ):
                    base_out = base_model(sample_b)
                base_result = base_post(base_out, torch.tensor([[width_b, height_b]], device=device))
                b_lab, b_box, b_score = unpack(base_module, base_result)
            except Exception as exc:  # noqa: BLE001 - report and continue per image
                skipped.append((name, f"inference failed: {exc}"))
                print(f"skip {name}: {exc}")
                continue

            o = per_image_counts(
                o_lab, o_box, o_score, gt_labels, gt_boxes,
                args.threshold, args.iou, args.max_dets,
            )
            b = per_image_counts(
                b_lab, b_box, b_score, gt_labels, gt_boxes,
                args.threshold, args.iou, args.max_dets,
            )
            rows.append(
                {
                    "image": name,
                    "gt": len(gt_labels),
                    "base_tp": b[0], "base_fp": b[1], "base_fn": b[2],
                    "base_precision": round(b[3], 4), "base_recall": round(b[4], 4),
                    "base_f1": round(b[5], 4),
                    "ours_tp": o[0], "ours_fp": o[1], "ours_fn": o[2],
                    "ours_precision": round(o[3], 4), "ours_recall": round(o[4], 4),
                    "ours_f1": round(o[5], 4),
                    "delta_tp": o[0] - b[0],
                    "delta_f1": round(o[5] - b[5], 4),
                    "delta_recall": round(o[4] - b[4], 4),
                    "delta_precision": round(o[3] - b[3], 4),
                }
            )
            if index % 10 == 0:
                print(f"  {index}/{len(names)}")

    rows.sort(key=lambda r: (r["delta_f1"], r["delta_recall"], r["delta_tp"]), reverse=True)
    output = run_dir / "duo_candidate_ranking.csv"
    with output.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()) if rows else [])
        writer.writeheader()
        writer.writerows(rows)
    print(f"Saved ranking: {output} ({len(rows)} images)")

    if missing_in_ours:
        (candidate_dir / "missing_in_ours.txt").write_text(
            "\n".join(missing_in_ours) + "\n", encoding="utf-8"
        )

    rendered = []
    top_rows = rows[: max(0, args.top_k)]
    if not have_vis:
        print("Triplets skipped: Baseline/Ours_6 visualization folders were not found")
    for rank, row in enumerate(top_rows, 1):
        if not have_vis:
            break
        name = row["image"]
        try:
            gt_panel = render_gt_panel(
                image_dir / name, by_image.get(by_file[name], []), categories,
                args.panel_width, Image, ImageDraw, ImageFont,
            )
            base_panel = read_panel(base_dir / name, args.panel_width, Image)
            ours_panel = read_panel(ours_dir / name, args.panel_width, Image)
            titles = [
                f"GT  {name}",
                f"Baseline  F1={row['base_f1']:.4f}",
                f"Ours_6  F1={row['ours_f1']:.4f}",
            ]
            canvas = compose_triplet(
                [gt_panel, base_panel, ours_panel], titles, name,
                args.layout, args.panel_width, Image, ImageDraw, ImageFont,
            )
            triplet_name = f"{rank:03d}_{name}"
            triplet_path = candidate_dir / triplet_name
            save_kwargs = {"quality": 92} if triplet_path.suffix.lower() in {".jpg", ".jpeg"} else {}
            canvas.save(triplet_path, **save_kwargs)
            rendered.append({"rank": rank, "image": name, "triplet": f"candidates/{triplet_name}",
                             "base_f1": row["base_f1"], "ours_f1": row["ours_f1"],
                             "delta_f1": row["delta_f1"]})
        except Exception as exc:  # noqa: BLE001 - report and continue
            skipped.append((name, f"triplet failed: {exc}"))
            print(f"triplet failed {name}: {exc}")

    index_path = candidate_dir / "candidates_index.csv"
    with index_path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(
            handle, fieldnames=["rank", "image", "triplet", "base_f1", "ours_f1", "delta_f1"]
        )
        writer.writeheader()
        writer.writerows(rendered)
    print(f"Saved {len(rendered)} triplet(s) to {candidate_dir}")

    if skipped:
        skipped_path = candidate_dir / "skipped.txt"
        skipped_path.write_text(
            "\n".join(f"{name}\t{reason}" for name, reason in skipped) + "\n",
            encoding="utf-8",
        )
        print(f"Skipped {len(skipped)} image(s); details: {skipped_path}")

    header = ("image", "gt", "base_f1", "ours_f1", "delta_f1", "delta_tp", "delta_recall")
    print("\t".join(header))
    for row in top_rows:
        print("\t".join(str(row[key]) for key in header))


if __name__ == "__main__":
    main()
