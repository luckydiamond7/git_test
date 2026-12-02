"""Independent SAM enhancement and N_5 detection training ablation."""

import argparse
import os
import sys
from pathlib import Path
from pprint import pprint

import torch


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from D_FINE_N_UIE_Ours_6_no_join.components import (  # noqa: E402
    IndependentUIEDetector,
    build_sam_uie_from_checkpoint,
)
from D_FINE_N_UIE_Ours_6_no_join.solver import N5IndependentSolver
from D_FINE_N_UIE_Ours_6_no_join import region_data
from src.core import YAMLConfig, yaml_utils  # noqa: E402
from src.misc import dist_utils  # noqa: E402


def safe_get_rank():
    if torch.distributed.is_available() and torch.distributed.is_initialized():
        return torch.distributed.get_rank()
    return 0


def print_training_complexity(model,yaml_cfg):
    from D_FINE_N_UIE_Ours_6_no_join.profile_model import measure_joint,format_report
    with torch.random.fork_rng(devices=[]):
        report=measure_joint(model,yaml_cfg)
    print(format_report(report),flush=True)
    return report


def build_config(args):
    update_dict = yaml_utils.parse_cli(args.update)
    standard_keys = {
        "resume",
        "tuning",
        "device",
        "seed",
        "use_amp",
        "output_dir",
        "summary_dir",
    }
    update_dict.update(
        {key: getattr(args, key) for key in standard_keys if getattr(args, key) is not None}
    )
    cfg = YAMLConfig(args.config, **update_dict)
    cfg.yaml_cfg["use_wandb"] = False
    if "HGNetv2" in cfg.yaml_cfg:
        cfg.yaml_cfg["HGNetv2"]["pretrained"] = False

    if cfg.yaml_cfg.get("gradient_accumulation_steps") != 4:
        raise ValueError("This version requires gradient_accumulation_steps=4 for detection")
    detector = cfg.model
    enhancer = build_sam_uie_from_checkpoint(args.uie_pretrained_checkpoint)
    preview_dir = os.path.join(cfg.yaml_cfg["output_dir"], "enhanced_previews")
    cfg._model = IndependentUIEDetector(
        enhancer,
        detector,
        preview_dir=preview_dir,
        train_preview_interval=args.save_enhanced_every,
        preview_count=args.preview_count,
    )
    cfg.yaml_cfg["optimizer"].setdefault("params", []).insert(
        0,
        {
            "params": r"^enhancer\.",
            "lr": args.uie_lr,
            "weight_decay": args.uie_weight_decay,
            "joint_uie": True,
        },
    )
    return cfg


def main(args):
    if args.resume and args.tuning:
        raise ValueError("Use --resume for an Ours_6_no_join_1 checkpoint or --tuning for COCO, not both")
    if not args.resume and not args.tuning:
        raise ValueError(
            "Independent Ours_6_no_join_1 training requires -t weights/dfine_n_coco.pth "
            "to match the V2 initialization protocol"
        )
    if args.tuning:
        allowed = (PROJECT_ROOT / "weights" / "dfine_n_coco.pth").resolve()
        supplied = Path(args.tuning).expanduser().resolve()
        if supplied != allowed:
            raise ValueError(
                f"Ours_6_no_join_1 only accepts shared COCO checkpoint {allowed}; got {supplied}"
            )

    if args.uie_region_weight < 0 or args.uie_vgg_weight < 0 or args.uie_loss_weight <= 0:
        raise ValueError("Enhancement loss weights must be nonnegative")
    dist_utils.setup_distributed(args.print_rank, args.print_method, seed=args.seed)
    if dist_utils.get_world_size() != 1:
        raise ValueError("Use this independent-task ablation on one GPU per experiment")
    cfg = build_config(args)
    if safe_get_rank() == 0:
        print("Ours_6_no_join_1 independent SAM UIE / N_5 D-FINE config:")
        pprint(cfg.yaml_cfg)
        print(f"Pipeline parameters: {sum(p.numel() for p in cfg.model.parameters()):,}")
        print_training_complexity(cfg.model, cfg.yaml_cfg)
    solver = N5IndependentSolver(cfg, args)
    if args.test_only:
        solver.val()
    else:
        solver.fit()
    dist_utils.cleanup()


def build_parser():
    parser = argparse.ArgumentParser(description="Ours_6_no_join_1: Independent SAM enhancement / N_5 detection, physical batches")
    parser.add_argument("-c", "--config", required=True)
    parser.add_argument("-r", "--resume")
    parser.add_argument("-t", "--tuning")
    parser.add_argument("-d", "--device")
    parser.add_argument("--seed", type=int)
    parser.add_argument("--use-amp", action="store_true", default=None)
    parser.add_argument("--output-dir")
    parser.add_argument("--summary-dir")
    parser.add_argument("--test-only", action="store_true")
    parser.add_argument("-u", "--update", nargs="+")
    parser.add_argument("--print-method", default="builtin")
    parser.add_argument("--print-rank", type=int, default=0)
    parser.add_argument("--local-rank", type=int)

    parser.add_argument(
        "--uie-pretrained-checkpoint",
        default="/root/sqwu/D-FINE/UIE_Net2/outputs/SAMRegionEnhanceNet/best_psnr.pth",
    )
    parser.add_argument(
        "--uie-train-input", default="/root/sqwu/D-FINE/UIE_Net2/data/LSUI/train/input/"
    )
    parser.add_argument(
        "--uie-train-target", default="/root/sqwu/D-FINE/UIE_Net2/data/LSUI/train/target/"
    )
    parser.add_argument("--uie-train-regions", default="/root/sqwu/D-FINE/UIE_Net2/data/LSUI/train/input-regions")
    parser.add_argument("--uie-region-weight", type=float, default=0.2)
    parser.add_argument("--uie-vgg-weight", type=float, default=1.0)
    parser.add_argument("--uie-resize", type=int, default=256)
    parser.add_argument("--uie-batch-size", type=int, default=1)
    parser.add_argument("--uie-num-workers", type=int, default=2)
    parser.add_argument("--uie-loss-weight", type=float, default=1.0)
    parser.add_argument("--uie-lr", type=float, default=5e-5)
    parser.add_argument("--uie-weight-decay", type=float, default=0.0)
    parser.add_argument("--save-enhanced-every", type=int, default=500)
    parser.add_argument("--preview-count", type=int, default=4)
    parser.add_argument("--max-train-steps", type=int, default=0)
    parser.add_argument("--max-val-steps", type=int, default=0)
    return parser


if __name__ == "__main__":
    main(build_parser().parse_args())
