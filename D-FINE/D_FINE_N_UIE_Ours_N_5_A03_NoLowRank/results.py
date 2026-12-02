"""Render the two paper tables from all-mode JSON reports."""
import argparse
import json
from pathlib import Path

LABELS = {"baseline": "D-FINE-N Baseline", "n5": "Ours_N_5", "a03": "A03 – No Low-Rank",
          "a04": "A04 – No NativeHFBridge", "a05": "A05 – Global Top-300"}
FIELDS = ["mAP", "mAP50", "mAP75", "AP-S", "AP-M", "AP-L", "params_M", "flops_estimate_G", "latency_ms", "fps"]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("reports", type=Path, nargs="*")
    args = parser.parse_args()
    rows = {}
    environments = set()
    for file in args.reports:
        report = json.loads(file.read_text())
        key = report["model"], report["dataset"]
        if key in rows or any(field not in report for field in FIELDS):
            raise ValueError(f"Duplicate or incomplete all-mode report: {file}")
        environments.add(tuple(report[k] for k in ("torch", "torchvision", "cuda", "gpu", "timing")))
        rows[key] = report
    if len(environments) > 1:
        raise ValueError("Inconsistent benchmark environments")
    for ds in ("duo", "utdac2020"):
        print(f"\n### {ds.upper()}\n")
        print("| Model | mAP | mAP50 | mAP75 | AP-S | AP-M | AP-L | Params (M) | FLOPs (G) | Latency (ms/image) | FPS |")
        print("|" + "---|" * 11)
        for model, label in LABELS.items():
            row = rows.get((model, ds), {})
            cells = [f"{row[k]:.4f}" if row.get(k) is not None else "N/A" for k in FIELDS]
            print("| " + " | ".join([label, *cells]) + " |")
        print("\nAP in percent. FLOPs are calflops estimates with project custom-op reserves. "
              "Latency includes postprocessing at FP32, batch 1, 640x640; FPS in images/s.")


if __name__ == "__main__":
    main()
