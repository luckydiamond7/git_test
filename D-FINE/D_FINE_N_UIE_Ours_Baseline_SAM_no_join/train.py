"""Train or evaluate the original D-FINE baseline with frozen SAM inputs."""

import argparse
import json
from pathlib import Path

import torch

from D_FINE_N_Baseline.solver import BaselineDetSolver
# Register the shared SAM-aware dataset and collate implementations only.
from D_FINE_N_UIE_Ours_Baseline_join import region_data  # noqa: F401
from src.core import YAMLConfig
from src.misc import dist_utils

from .model import EnhancedLoader, FrozenSAM


class FrozenSAMSolver(BaselineDetSolver):
    def _setup(self):
        super()._setup()
        self.enhancer = FrozenSAM(self.cfg.yaml_cfg["sam_checkpoint"], self.device)

    def train(self):
        super().train()
        self.model.register_forward_hook(reject_nonfinite_training_boxes)
        self.train_dataloader = EnhancedLoader(self.train_dataloader, self.enhancer)
        self.val_dataloader = EnhancedLoader(self.val_dataloader, self.enhancer)

    def eval(self):
        super().eval()
        self.val_dataloader = EnhancedLoader(self.val_dataloader, self.enhancer)

    def state_dict(self):
        state = super().state_dict()
        state["frozen_sam"] = self.enhancer.identity
        return state

    def load_state_dict(self, state):
        if state.get("frozen_sam", {}).get("sha256") != self.enhancer.identity["sha256"]:
            raise ValueError("Checkpoint requires the frozen SAM weights used during training")
        super().load_state_dict(state)


def reject_nonfinite_training_boxes(model, inputs, outputs):
    # Keep the upstream AMP diagnostic from writing NaN.pth at the project root.
    if model.training and not torch.isfinite(outputs["pred_boxes"]).all().item():
        raise FloatingPointError("Detector produced nonfinite training boxes")


def checked_path(value, directory=False):
    path = Path(value)
    exists = path.is_dir() if directory else path.is_file()
    if not exists:
        raise FileNotFoundError(path)
    return path


def check_inputs(cfg, args):
    expected_mapping = list(enumerate(cfg.yaml_cfg["category_names"]))
    for key in ("train_dataloader", "val_dataloader"):
        dataset = cfg.yaml_cfg[key]["dataset"]
        for directory in ("img_folder", "region_dir"):
            checked_path(dataset[directory], directory=True)
        regions = Path(dataset["region_dir"])
        checked_path(regions / "regions", directory=True)
        annotation = checked_path(dataset["ann_file"])
        with annotation.open(encoding="utf-8") as stream:
            coco = json.load(stream)
        expected = set(range(cfg.yaml_cfg["num_classes"]))
        if {item["id"] for item in coco["categories"]} != expected:
            raise ValueError(f"Expected zero-based COCO category IDs in {annotation}")
        if not coco["images"] or any(item["category_id"] not in expected for item in coco["annotations"]):
            raise ValueError(f"Invalid COCO image/category records: {annotation}")
        mapping = sorted((item["id"], item["name"]) for item in coco["categories"])
        if mapping != expected_mapping:
            raise ValueError(f"Unexpected class order or names in {annotation}: {mapping}")
        print(key, annotation, mapping)
    checked_path(cfg.yaml_cfg["sam_checkpoint"])
    checked_path(args.resume or args.tuning)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("-c", "--config", required=True)
    weights = parser.add_mutually_exclusive_group(required=True)
    weights.add_argument("-r", "--resume")
    weights.add_argument("-t", "--tuning")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--test-only", action="store_true")
    mode.add_argument("--verify", action="store_true")
    parser.add_argument("--output-dir")
    parser.add_argument("--sam-checkpoint")
    args = parser.parse_args()
    if args.test_only and (not args.resume or not args.output_dir):
        parser.error("--test-only requires --resume and an isolated --output-dir")
    if args.verify and (not args.output_dir or not args.tuning):
        parser.error("--verify requires --tuning and an isolated --output-dir")
    if (args.verify or args.test_only) and Path(args.output_dir).exists() and any(Path(args.output_dir).iterdir()):
        parser.error("Verification/evaluation output directory must be empty")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable in the selected Python environment")
    cfg = YAMLConfig(args.config, **{
        key: getattr(args, key) for key in ("resume", "tuning", "output_dir", "sam_checkpoint")
        if getattr(args, key) is not None
    })
    if args.verify or args.test_only:
        cfg.summary_dir = None
        cfg.yaml_cfg["summary_dir"] = None
    check_inputs(cfg, args)
    dist_utils.setup_distributed(seed=0)
    try:
        solver = FrozenSAMSolver(cfg)
        if args.verify:
            from .verify import verify_iteration

            verify_iteration(solver)
        elif args.test_only:
            solver.val()
        else:
            solver.fit()
    finally:
        dist_utils.cleanup()


if __name__ == "__main__":
    main()
