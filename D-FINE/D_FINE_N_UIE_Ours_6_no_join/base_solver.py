"""Checkpoint metadata and preview helpers for the independent-task ablation."""
import itertools

from src.misc import dist_utils
from src.solver._solver import BaseSolver


class IndependentBaseSolver(BaseSolver):
    def __init__(self, cfg, args):
        super().__init__(cfg)
        self.joint_args = args  # Preserve CLI settings; no joint objective is used.
        self.best_detection_metrics = {"stg1": float("-inf"), "stg2": float("-inf")}

    def state_dict(self):
        state = super().state_dict()
        state.pop("uie_criterion", None)
        state["best_detection_metrics"] = self.best_detection_metrics
        state["uie_loss_config"] = {
            "region_weight": self.joint_args.uie_region_weight,
            "vgg_weight": self.joint_args.uie_vgg_weight,
            "uie_loss_weight": self.joint_args.uie_loss_weight,
        }
        state["sam_uie_config"] = self._joint_module(self.model).enhancer.model_config()
        return state

    def load_state_dict(self, state):
        super().load_state_dict(state)
        self.best_detection_metrics = state.get(
            "best_detection_metrics", self.best_detection_metrics
        )

    @staticmethod
    def _joint_module(module):
        return dist_utils.de_parallel(module)

    @staticmethod
    def _limit_loader(loader, max_steps):
        if max_steps <= 0:
            return loader

        class LimitedLoader:
            def __iter__(self):
                return itertools.islice(loader, max_steps)

            def __len__(self):
                return min(len(loader), max_steps)

        return LimitedLoader()

    def _set_preview(self, module, mode, epoch):
        self._joint_module(module).set_preview_context(mode, epoch)
