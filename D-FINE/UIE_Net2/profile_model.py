"""One-command Lite UIE complexity, memory and speed profiler."""

import argparse
import sys
import time
from pathlib import Path

import torch
from calflops import calculate_flops
from torch import nn


UIE_ROOT = Path(__file__).resolve().parent
PROJECT_ROOT = UIE_ROOT.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from UIE_Net.model import LiteUIEEnhancer, load_enhancer  # noqa: E402


def human_count(value):
    value = float(value)
    for suffix in ("", "K", "M", "G", "T"):
        if abs(value) < 1000.0 or suffix == "T":
            return f"{value:.3f}{suffix}"
        value /= 1000.0


def human_bytes(value):
    value = float(value)
    for suffix in ("B", "KiB", "MiB", "GiB", "TiB"):
        if abs(value) < 1024.0 or suffix == "TiB":
            return f"{value:.3f} {suffix}"
        value /= 1024.0


def tensor_shape(output):
    if isinstance(output, torch.Tensor):
        return tuple(output.shape)
    if isinstance(output, (tuple, list)):
        return [tensor_shape(item) for item in output]
    return type(output).__name__


def module_operations(module, inputs, output):
    """Return core Conv/Linear (MACs, 2*MACs FLOPs) for one leaf module.

    Headline totals are always produced by calflops, exactly like V2. These
    values are only used to explain which learned layers dominate computation.
    """
    if not isinstance(output, torch.Tensor):
        return 0, 0
    output_elements = output.numel()

    if isinstance(module, nn.Conv2d):
        kernel_multiplications = (
            module.kernel_size[0]
            * module.kernel_size[1]
            * module.in_channels
            // module.groups
        )
        macs = output_elements * kernel_multiplications
        return macs, 2 * macs

    if isinstance(module, nn.Linear):
        macs = output_elements * module.in_features
        return macs, 2 * macs

    return 0, 0


def profile_layers(model, sample):
    rows = []
    hooks = []

    def register(name, module):
        if any(module.children()):
            return

        def hook(current_module, inputs, output):
            parameters = sum(p.numel() for p in current_module.parameters(recurse=False))
            macs, flops = module_operations(current_module, inputs, output)
            rows.append(
                {
                    "name": name,
                    "type": current_module.__class__.__name__,
                    "output": tensor_shape(output),
                    "params": parameters,
                    "macs": macs,
                    "flops": flops,
                }
            )

        hooks.append(module.register_forward_hook(hook))

    for name, module in model.named_modules():
        if name:
            register(name, module)

    try:
        with torch.inference_mode():
            output = model(sample)
    finally:
        for hook in hooks:
            hook.remove()

    total_macs = sum(row["macs"] for row in rows)
    total_flops = sum(row["flops"] for row in rows)
    return output, rows, total_macs, total_flops


def print_layer_table(rows):
    print("\nPer-layer statistics")
    print("-" * 118)
    print(f"{'Layer':<42} {'Type':<20} {'Output shape':<24} {'Params':>10} {'Core MACs':>10} {'2xMACs':>10}")
    print("-" * 118)
    for row in rows:
        print(
            f"{row['name']:<42.42} "
            f"{row['type']:<20.20} "
            f"{str(row['output']):<24.24} "
            f"{human_count(row['params']):>10} "
            f"{human_count(row['macs']):>10} "
            f"{human_count(row['flops']):>10}"
        )
    print("-" * 118)


def benchmark(model, sample, device, warmup, iterations):
    if warmup < 0 or iterations < 1:
        raise ValueError("warmup must be >= 0 and iterations must be >= 1")

    with torch.inference_mode():
        for _ in range(warmup):
            model(sample)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
            baseline_allocated = torch.cuda.memory_allocated(device)
            baseline_reserved = torch.cuda.memory_reserved(device)
            torch.cuda.reset_peak_memory_stats(device)
        else:
            baseline_allocated = baseline_reserved = 0

        start = time.perf_counter()
        for _ in range(iterations):
            output = model(sample)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        elapsed = time.perf_counter() - start

    result = {
        "output": output,
        "elapsed": elapsed,
        "latency_batch_ms": elapsed * 1000.0 / iterations,
        "latency_image_ms": elapsed * 1000.0 / (iterations * sample.shape[0]),
        "fps": iterations * sample.shape[0] / elapsed,
        "baseline_allocated": baseline_allocated,
        "baseline_reserved": baseline_reserved,
        "peak_allocated": 0,
        "peak_reserved": 0,
    }
    if device.type == "cuda":
        result["peak_allocated"] = torch.cuda.max_memory_allocated(device)
        result["peak_reserved"] = torch.cuda.max_memory_reserved(device)
    return result


def main(args):
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable")

    model = (
        load_enhancer(args.checkpoint, device)
        if args.checkpoint
        else LiteUIEEnhancer().to(device).eval()
    )
    parameters = sum(parameter.numel() for parameter in model.parameters())
    trainable = sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)
    buffers = sum(buffer.numel() for buffer in model.buffers())
    parameter_bytes = sum(parameter.numel() * parameter.element_size() for parameter in model.parameters())
    buffer_bytes = sum(buffer.numel() * buffer.element_size() for buffer in model.buffers())
    sample = torch.rand(args.batch_size, 3, args.height, args.width, device=device)

    output, rows, layer_macs, layer_core_flops = profile_layers(model, sample)
    flops, macs, calflops_parameters = calculate_flops(
        model=model,
        input_shape=tuple(sample.shape),
        print_results=False,
        print_detailed=False,
        output_as_string=False,
    )
    flops = int(flops)
    macs = int(macs)
    calflops_parameters = int(calflops_parameters)

    print("\nLite UIE model profile")
    print("=" * 72)
    print(f"Device: {device}")
    print(f"Model config: {model.model_config()}")
    print(f"Input shape: {tuple(sample.shape)}")
    print(f"Output shape: {tuple(output.shape)}")
    print("Complexity source: calflops (same tool and convention as lite_uie_dfine_v2)")
    print(f"Parameters: {parameters:,}")
    print(f"Parameters (M): {parameters / 1e6:.6f} M")
    print(f"calflops parameters: {calflops_parameters:,}")
    print(f"Trainable parameters: {trainable:,}")
    print(f"Buffers: {buffers:,} ({human_count(buffers)})")
    print(f"Parameter memory: {human_bytes(parameter_bytes)}")
    print(f"Parameter + buffer memory: {human_bytes(parameter_bytes + buffer_bytes)}")
    print(f"MACs / batch: {macs:,}")
    print(f"MACs / image (M): {macs / args.batch_size / 1e6:.6f} M")
    print(f"MACs / image (G): {macs / args.batch_size / 1e9:.9f} G")
    print(f"FLOPs / batch: {flops:,}")
    print(f"FLOPs / image (M): {flops / args.batch_size / 1e6:.6f} M")
    print(f"FLOPs / image (G): {flops / args.batch_size / 1e9:.9f} G")
    print(f"Per-layer Conv/Linear MACs check: {layer_macs:,}")
    print(f"Per-layer core 2xMACs check: {layer_core_flops:,}")

    if not args.no_layer_stats:
        print_layer_table(rows)

    print(f"\nBenchmarking: warmup={args.warmup}, iterations={args.iterations} ...", flush=True)
    result = benchmark(model, sample, device, args.warmup, args.iterations)
    print("\nSpeed and memory")
    print("=" * 72)
    print(f"Total benchmark time: {result['elapsed']:.4f} s")
    print(f"Latency: {result['latency_batch_ms']:.4f} ms/batch")
    print(f"Latency: {result['latency_image_ms']:.4f} ms/image")
    print(f"FPS: {result['fps']:.3f} images/s")
    if device.type == "cuda":
        print(f"CUDA baseline allocated: {human_bytes(result['baseline_allocated'])}")
        print(f"CUDA peak allocated: {human_bytes(result['peak_allocated'])}")
        print(f"CUDA peak allocated increase: {human_bytes(max(0, result['peak_allocated'] - result['baseline_allocated']))}")
        print(f"CUDA baseline reserved: {human_bytes(result['baseline_reserved'])}")
        print(f"CUDA peak reserved: {human_bytes(result['peak_reserved'])}")
    else:
        print("CUDA peak memory: N/A (CPU profiling)")

    print("\nCounting convention")
    print("=" * 72)
    print("Headline Params/MACs/FLOPs use calflops, matching lite_uie_dfine_v2.")
    print("The per-layer table is a diagnostic Conv/Linear MAC breakdown only.")
    print("Do not sum the per-layer 2xMACs column as a replacement for calflops FLOPs.")


def parse_args():
    parser = argparse.ArgumentParser(
        description="Report Lite UIE FLOPs, MACs, parameters, peak CUDA memory, FPS and layers"
    )
    parser.add_argument("--checkpoint")
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--height", type=int, default=640)
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--iterations", type=int, default=100)
    parser.add_argument("--no-layer-stats", action="store_true")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    return parser.parse_args()


if __name__ == "__main__":
    main(parse_args())
