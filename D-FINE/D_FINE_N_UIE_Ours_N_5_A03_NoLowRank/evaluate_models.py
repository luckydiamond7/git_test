"""Evaluate one trained detector per process under the common paper protocol."""
import argparse
import importlib
import json
from pathlib import Path
import statistics

import numpy as np
import torch
import torchvision
from src.core import YAMLConfig
from src.solver.det_engine import evaluate
from tools.benchmark_latency import estimate_flops

ROOT = Path("/T2007001/lyp/Mymodel/D-FINE")
MODELS = {
    "baseline": "D_FINE_N_Baseline",
    "n5": "D_FINE_N_UIE_Ours_N_5",
    "a03": "D_FINE_N_UIE_Ours_N_5_A03_NoLowRank",
    "a04": "D_FINE_N_UIE_Ours_N_5_A04_NoHFBridge",
    "a05": "D_FINE_N_UIE_Ours_N_5_A05_GlobalTop300",
}
AP_KEYS = ["mAP", "mAP50", "mAP75", "AP-S", "AP-M", "AP-L"]


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("model", choices=MODELS)
    parser.add_argument("dataset", choices=["duo", "utdac2020"])
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--mode", choices=["all", "accuracy", "speed", "flops", "params"], default="all")
    parser.add_argument("--json", type=Path)
    args = parser.parse_args()
    package = MODELS[args.model]
    ds = args.dataset
    if args.model == "baseline":
        filename = f"dfine_hgnetv2_n_{ds}_baseline.yml"
    else:
        importlib.import_module(package + ".model")
        filename = f"config_{ds}.yml"
    cfg = YAMLConfig(str(ROOT / package / filename))
    cfg.yaml_cfg["HGNetv2"]["pretrained"] = False
    # Share precisely the validation split used by the original dataset configs.
    dataset = cfg.yaml_cfg["val_dataloader"]["dataset"]
    dataset_root = ROOT / "data" / ds.upper()
    dataset["img_folder"] = str(dataset_root / "images" / Path(dataset["img_folder"]).name)
    dataset["ann_file"] = str(dataset_root / "annotations" / Path(dataset["ann_file"]).name)
    ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    if args.model.startswith("a"):
        if (ckpt.get("architecture"), ckpt.get("experiment")) != (package, cfg.yaml_cfg["exp_name"]):
            raise ValueError("Checkpoint architecture/dataset mismatch")
    elif args.model == "n5":
        architecture = importlib.import_module(package + ".model").ARCHITECTURE
        if ckpt.get("architecture") != architecture:
            raise ValueError("Expected original full N5 checkpoint")
    model = cfg.model
    ema = ckpt.get("ema") is not None
    model.load_state_dict(ckpt["ema"]["module"] if ema else ckpt["model"], strict=True)
    del ckpt
    model.eval()
    result = dict(model=args.model, dataset=ds, checkpoint=str(args.checkpoint.resolve()),
                  weights="ema" if ema else "model", params_M=sum(p.numel() for p in model.parameters()) / 1e6)
    if args.mode != "params":
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cudnn.benchmark = False
        device = torch.device("cuda")
        model.to(device)
        post = cfg.postprocessor.to(device).eval()
        loader = cfg.val_dataloader
        result.update(gpu=torch.cuda.get_device_name(), torch=str(torch.__version__),
                      torchvision=str(torchvision.__version__), cuda=torch.version.cuda)
    if args.mode in ("all", "accuracy"):
        evaluator = cfg.evaluator
        stats, evaluator = evaluate(model, cfg.criterion.to(device), post, loader, evaluator, device, -1, False)
        params = evaluator.coco_eval["bbox"].params
        if not (np.allclose(params.iouThrs, np.linspace(.5, .95, 10))
                and list(params.areaRngLbl) == ["all", "small", "medium", "large"]
                and np.allclose(params.areaRng, [[0, 1e10], [0, 1024], [1024, 9216], [9216, 1e10]])
                and list(params.maxDets) == [1, 10, 100]):
            raise ValueError("Evaluator differs from the standard COCO bbox protocol")
        result.update({k: float(v)*100 if v >= 0 else None for k, v in zip(AP_KEYS, stats["coco_eval_bbox"][:6])})
    if args.mode in ("all", "speed", "flops"):
        images, targets = next(iter(loader))
        if list(images.shape[1:]) != [3, 640, 640]:
            raise ValueError(f"Unexpected input shape {images.shape}")
        samples = [(im.unsqueeze(0).to(device), t["orig_size"].reshape(1, 2).to(device))
                   for im, t in zip(images, targets)]
    if args.mode in ("all", "speed"):
        if "RTX 3090" not in result["gpu"] or "3090 Ti" in result["gpu"]:
            raise ValueError("Paper latency requires RTX 3090")
        elapsed = []
        for step in range(350):
            image, size = samples[step % len(samples)]
            start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            start.record()
            post(model(image), size)
            end.record()
            end.synchronize()
            if step >= 50:
                elapsed.append(start.elapsed_time(end))
        latency = statistics.mean(elapsed)
        result.update(latency_ms=latency, fps=1000 / latency, timing="FP32 eval forward + postprocess, B1, 640x640, 50 warmup/300 timed")
    if args.mode in ("all", "flops"):
        image, size = samples[0]
        complexity = estimate_flops(model, (image, None, size), False)
        result.update(flops_estimate_G=complexity["total"] / 1e9, flops_detail=complexity,
                      flops_scope="calflops detector forward only; 2 FLOPs/MAC plus project heuristic reserves; "
                                  "interpolation, grid sampling, TopK, gather and elementwise operations lack complete coverage")
    print(json.dumps(result, indent=2))
    if args.json:
        with args.json.open("x", encoding="utf-8") as stream:
            json.dump(result, stream, indent=2)


if __name__ == "__main__":
    main()
