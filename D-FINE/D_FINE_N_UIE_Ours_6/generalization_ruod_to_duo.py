"""Native RUOD-to-DUO generalization test using the project's original solver/evaluator."""

import argparse
import sys
from argparse import Namespace
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
VARIANT = Path(__file__).resolve().parent.name
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


def native_args(args):
    # Keep the RUOD config and its 10-class head so the RUOD checkpoint loads
    # strictly. Only replace the native validation dataset with DUO. RUOD IDs
    # 0..3 exactly match DUO's four category IDs/names; extra IDs 4..9 are not
    # DUO evaluation categories and are ignored by the native COCO evaluator.
    update = [
        f"val_dataloader.dataset.img_folder={args.duo_image_dir}",
        f"val_dataloader.dataset.ann_file={args.duo_annotation}",
        "val_dataloader.dataset.type=Ours6SAMCocoDetection",
        "val_dataloader.collate_fn.type=Ours6SAMBatchImageCollateFunction",
        f"val_dataloader.total_batch_size={args.batch_size}",
    ]
    return Namespace(
        config=args.config,
        resume=args.checkpoint,
        tuning=None,
        device=args.device,
        seed=args.seed,
        use_amp=args.use_amp,
        output_dir=args.output_dir,
        summary_dir=None,
        test_only=True,
        update=update,
        print_method="builtin",
        print_rank=0,
        local_rank=None,
        uie_pretrained_checkpoint=args.uie_pretrained_checkpoint,
        uie_train_input="/root/sqwu/D-FINE/UIE_Net2/data/LSUI/train/input/",
        uie_train_target="/root/sqwu/D-FINE/UIE_Net2/data/LSUI/train/target/",
        uie_train_regions="/root/sqwu/D-FINE/UIE_Net2/data/LSUI/train/input-regions",
        uie_region_weight=.2,
        uie_vgg_weight=1.,
        uie_resize=256,
        uie_batch_size=1,
        uie_num_workers=2,
        uie_loss_weight=1.0,
        uie_lr=5e-5,
        uie_weight_decay=0.0,
        save_enhanced_every=0,
        preview_count=0,
        max_train_steps=0,
        max_val_steps=0,
    )


def main(args):
    expected = {'D_FINE_N_UIE_Ours_6':'dfine_n_n5_ruod.yml'}
    if VARIANT not in expected:
        raise RuntimeError(f"Unsupported project directory: {VARIANT}")
    if Path(args.config).name != expected[VARIANT]:
        raise ValueError(
            f"This is a RUOD-to-DUO test. Expected RUOD config "
            f"{expected[VARIANT]}, got {args.config}"
        )
    for path, description in (
        (args.checkpoint, "RUOD checkpoint"),
        (args.duo_image_dir, "DUO image directory"),
        (args.duo_annotation, "DUO annotation"),
    ):
        if not Path(path).exists():
            raise FileNotFoundError(f"{description} does not exist: {path}")

    print("RUOD -> DUO native generalization evaluation")
    print(f"Variant: {VARIANT}")
    print("Model/head: RUOD 10 classes (unchanged)")
    print(f"Native val images: {args.duo_image_dir}")
    print(f"Native val annotations: {args.duo_annotation}")
    print("Shared category mapping: 0 holothurian, 1 echinus, 2 scallop, 3 starfish")
    forwarded = native_args(args)

    from D_FINE_N_UIE_Ours_6.train_joint import main as original_main

    # This calls the project's original config builder, solver.val(), evaluate(),
    # postprocessor, and CocoEvaluator. No original source file is modified.
    original_main(forwarded)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description=f"Native RUOD-trained -> DUO-test generalization evaluation for {VARIANT}."
    )
    parser.add_argument("-c", "--config", required=True, help="RUOD configuration file")
    parser.add_argument("-r", "--checkpoint", required=True, help="RUOD-trained best_stg2.pth")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--duo-image-dir", default="/root/sqwu/D-FINE/data/DUO/images/val")
    parser.add_argument(
        "--duo-annotation",
        default="/root/sqwu/D-FINE/data/DUO/annotations/instances_val_zero_based.json",
    )
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("-d", "--device", default=None)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--use-amp", action="store_true")
    parser.add_argument(
        "--uie-pretrained-checkpoint",
        default="/root/sqwu/D-FINE/UIE_Net2/outputs/SAMRegionEnhanceNet/best_psnr.pth",
    )
    main(parser.parse_args())
