"""Independent entry point for the D_FINE_N_UIE_Ours_N_5 experiments."""

import argparse
import os
import sys
from pprint import pprint

import torch

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)

from D_FINE_N_UIE_Ours_N_5 import model as n5_model
from D_FINE_N_UIE_Ours_N_5.solver import N5DetSolver  # noqa: E402
from src.core import YAMLConfig, yaml_utils  # noqa: E402
from src.misc import dist_utils  # noqa: E402


def safe_get_rank():
    if torch.distributed.is_available() and torch.distributed.is_initialized():
        return torch.distributed.get_rank()
    return 0


def main(args):
    dist_utils.setup_distributed(args.print_rank, args.print_method, seed=args.seed)
    assert not all([args.tuning, args.resume]), "Only support tuning or resume at one time"

    if not (args.tuning or args.resume):
        raise ValueError("Use -t weights/dfine_n_coco.pth, or -r for resume/test")
    update_dict = yaml_utils.parse_cli(args.update)
    update_dict.update(
        {
            key: value
            for key, value in args.__dict__.items()
            if key != "update" and value is not None
        }
    )
    cfg = YAMLConfig(args.config, **update_dict)
    if args.resume or args.tuning:
        if "HGNetv2" in cfg.yaml_cfg:
            cfg.yaml_cfg["HGNetv2"]["pretrained"] = False

    if safe_get_rank() == 0:
        print("cfg:")
        pprint(cfg.__dict__)

    if cfg.yaml_cfg.get("gradient_accumulation_steps") != 4:
        raise ValueError("This version requires gradient_accumulation_steps=4")
    from D_FINE_N_UIE_Ours_N_5.profile_model import measure,enforce_baseline_budget,format_profile_report
    training_model=cfg.model
    with torch.random.fork_rng(devices=[]):
        budget=measure(training_model,640,640)
        enforce_baseline_budget(budget)
    if safe_get_rank()==0:
        print(format_profile_report(budget),flush=True)
    solver = N5DetSolver(cfg)
    if args.test_only:
        solver.val()
    else:
        solver.fit()
    dist_utils.cleanup()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("-c", "--config", type=str, required=True)
    parser.add_argument("-r", "--resume", type=str)
    parser.add_argument("-t", "--tuning", type=str)
    parser.add_argument("-d", "--device", type=str)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--use-amp", action="store_true")
    parser.add_argument("--output-dir", type=str)
    parser.add_argument("--summary-dir", type=str)
    parser.add_argument("--test-only", action="store_true", default=False)
    parser.add_argument("-u", "--update", nargs="+")
    parser.add_argument("--print-method", type=str, default="builtin")
    parser.add_argument("--print-rank", type=int, default=0)
    parser.add_argument("--local-rank", type=int)
    main(parser.parse_args())

