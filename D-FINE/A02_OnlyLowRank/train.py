"""Baseline solver with low-rank COCO tuning and experiment-specific resume."""
import argparse
from pathlib import Path

from D_FINE_N_Baseline.solver import BaselineDetSolver
from D_FINE_N_UIE_Ours_N_5.low_rank import factorize
from src.core import YAMLConfig
from src.misc import dist_utils
from .model import TARGET_RANKS


class Solver(BaselineDetSolver):
    @staticmethod
    def _matched_state(state, params):
        # Called by the original COCO loader after its class-head adaptation.
        expanded = dict(params)
        for name, rank in TARGET_RANKS.items():
            parent = name.rsplit(".", 1)[0]
            norm = "bn" if name.startswith("backbone.") else "norm"
            prefix = f"{parent}.{norm}"
            scale = params[prefix + ".weight"] / (params[prefix + ".running_var"] + 1e-5).sqrt()
            right, left, energy = factorize(params[name + ".weight"], scale, rank)
            for suffix, tensor in ((".reduce.weight", right), (".expand.weight", left)):
                key = name + suffix
                if state[key].shape != tensor.shape:
                    raise ValueError(f"Incompatible COCO factor: {key}")
                expanded[key] = tensor
            print(f"COCO factorization {name}: rank={rank}, retained energy={energy:.5f}")
        return BaselineDetSolver._matched_state(state, expanded)

    def state_dict(self):
        state = super().state_dict()
        state.update(architecture=__package__, experiment=self.cfg.yaml_cfg["exp_name"])
        return state

    def load_state_dict(self, state):
        if (state.get("architecture"), state.get("experiment")) != (__package__, self.cfg.yaml_cfg["exp_name"]):
            raise ValueError("Expected an A02 checkpoint for this dataset")
        super().load_state_dict(state)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("config")
    parser.add_argument("--resume")
    parser.add_argument("--test-only", action="store_true")
    parser.add_argument("--output-dir")
    args = parser.parse_args()
    settings = dict(use_amp=True, tuning=None if args.resume else "weights/dfine_n_coco.pth", resume=args.resume)
    if args.test_only:
        if not args.resume or not args.output_dir:
            parser.error("Evaluation requires --resume and an isolated --output-dir")
        settings.update(output_dir=args.output_dir, summary_dir=str(Path(args.output_dir) / "tensorboard"))
    dist_utils.setup_distributed(seed=0)
    try:
        solver = Solver(YAMLConfig(args.config, **settings))
        if args.test_only:
            solver.val()
        else:
            solver.fit()
    finally:
        dist_utils.cleanup()


if __name__ == "__main__":
    main()
