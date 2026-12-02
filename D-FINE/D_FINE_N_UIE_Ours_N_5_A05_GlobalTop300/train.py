"""Train and resume this ablation using the original N5 training loop."""
import argparse
import json
from pathlib import Path

import torch
from src.core import YAMLConfig
from src.misc import dist_utils
from D_FINE_N_UIE_Ours_N_5.native_solver import DetSolver
from D_FINE_N_UIE_Ours_N_5.weight_transfer import load_coco_weights
from . import model as registered_model


class Solver(DetSolver):
    def load_tuning_state(self, path):
        if Path(path).resolve() != Path("weights/dfine_n_coco.pth").resolve():
            raise ValueError("Expected original D-FINE-N COCO checkpoint")
        checkpoint = torch.load(path, map_location="cpu")
        detector = dist_utils.de_parallel(self.model)
        report = load_coco_weights(detector, checkpoint)
        from D_FINE_N_UIE_Ours_N_5.initialization import initialize_subspaces
        cfg = self.cfg.yaml_cfg
        report["calibration"] = initialize_subspaces(
            detector, checkpoint, cfg["train_dataloader"]["dataset"]["img_folder"],
            **cfg["subspace_initialization"])
        source = checkpoint["ema"]["module"] if "ema" in checkpoint else checkpoint["model"]
        target = detector.state_dict()
        report["source_only"] = sorted(source.keys() - target.keys())
        report["shape_changes"] = {k: [list(source[k].shape), list(target[k].shape)]
                                   for k in source.keys() & target.keys() if source[k].shape != target[k].shape}
        directory = Path(self.cfg.yaml_cfg["metrics_dir"])
        directory.mkdir(parents=True, exist_ok=True)
        (directory / "initialization.json").write_text(json.dumps(report, indent=2))

    def state_dict(self):
        state = super().state_dict()
        state.update(architecture=__package__, experiment=self.cfg.yaml_cfg["exp_name"],
                     best_global=getattr(self, "best_global", -1),
                     best_stages=getattr(self, "best_stages", {}),
                     stage2_base_lrs=getattr(self, "stage2_base_lrs", None))
        return state

    def load_state_dict(self, state):
        if (state.get("architecture"), state.get("experiment")) != (__package__, self.cfg.yaml_cfg["exp_name"]):
            raise ValueError("Checkpoint architecture or dataset differs from the experiment")
        super().load_state_dict(state)
        for key in ("best_global", "best_stages", "stage2_base_lrs"):
            setattr(self, key, state[key])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("config")
    parser.add_argument("--resume")
    parser.add_argument("--verify-dir")
    args = parser.parse_args()
    dist_utils.setup_distributed(seed=0)
    settings = dict(use_amp=True, tuning=None if args.resume else "weights/dfine_n_coco.pth",
                    resume=args.resume)
    if args.verify_dir:
        settings.update(output_dir=args.verify_dir, metrics_dir=args.verify_dir,
                        summary_dir=str(Path(args.verify_dir) / "tensorboard"))
    try:
        solver = Solver(YAMLConfig(args.config, **settings))
        if args.verify_dir:
            from .verify import verify
            verify(solver)
        else:
            solver.fit()
    finally:
        dist_utils.cleanup()


if __name__ == "__main__":
    main()
