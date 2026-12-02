"""Joint solver for the original D-FINE-N baseline detector."""
from pathlib import Path
import torch
from .base_joint_solver import LiteUIEJointSolver

JOINT_ARCHITECTURE = "BASELINE_DFINE_N_SAM_JOINT"


class BaselineJointSolver(LiteUIEJointSolver):
    def load_tuning_state(self, path):
        checkpoint = torch.load(path, map_location="cpu", weights_only=False)
        pretrained = checkpoint["ema"]["module"] if "ema" in checkpoint else checkpoint["model"]
        detector = self._joint_module(self.model).detector
        # Keep dataset-specific classification heads freshly initialized (COCO has 80 classes).
        matched, info = self._matched_state(detector.state_dict(), pretrained)
        allowed = ("decoder.enc_score_head.", "decoder.dec_score_head.",
                   "decoder.denoising_class_embed.")
        # Older official checkpoints omit this deterministic sampling buffer.
        unexpected = [key for key in info["missed"]
                      if not key.startswith(allowed) and not key.endswith('.cross_attn.num_points_scale')]
        unexpected += [key for key in info["unmatched"] if not key.startswith(allowed)]
        if unexpected or not matched:
            raise ValueError(f"COCO checkpoint does not match original D-FINE-N: {unexpected}")
        detector.load_state_dict(matched, strict=False)
        self.detector_transfer_report = dict(matched_tensors=len(matched), **info)
        print(f"Loaded original baseline COCO detector: {info}")

    def detector_settings(self):
        cfg = self.cfg.yaml_cfg
        return {key: cfg.get(key) for key in (
            "num_classes", "DFINE", "HGNetv2", "HybridEncoder",
            "DFINETransformer", "criterion", "DFINECriterion")}

    def state_dict(self):
        state = super().state_dict()
        state.update(architecture=JOINT_ARCHITECTURE,
                     detector_settings=self.detector_settings(),
                     optimizer_step_policy="every_physical_batch",
                     joint_loss_config=self.joint_loss_config(),
                     detector_transfer_report=getattr(self, "detector_transfer_report", None))
        return state

    def joint_loss_config(self):
        args = self.joint_args
        return dict(uie_loss_weight=args.uie_loss_weight,
                    region_weight=args.uie_region_weight, vgg_weight=args.uie_vgg_weight)

    def load_resume_state(self, path):
        # Trusted project checkpoints include optimizer/scheduler objects, not only tensors.
        self.load_state_dict(torch.load(Path(path), map_location="cpu", weights_only=False))

    def load_state_dict(self, state):
        if state.get("architecture") != JOINT_ARCHITECTURE:
            raise ValueError("Resume/test requires a Baseline_join joint checkpoint")
        if state.get("detector_settings") != self.detector_settings():
            raise ValueError("Checkpoint detector/loss settings disagree with config")
        if state.get("optimizer_step_policy") != "every_physical_batch":
            raise ValueError("Checkpoint optimizer step policy disagrees")
        saved_loss = state.get("joint_loss_config", dict(
            uie_loss_weight=1.0, **state.get("uie_loss_config", {})))
        if saved_loss != self.joint_loss_config():
            raise ValueError("Checkpoint enhancement loss weights disagree with CLI")
        if state.get("sam_uie_config") != self._joint_module(self.model).enhancer.model_config():
            raise ValueError("Checkpoint SAM architecture disagrees")
        super().load_state_dict(state)
        self.detector_transfer_report = state.get("detector_transfer_report")

