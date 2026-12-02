"""Process-local solver adapter for D_FINE_N_Baseline."""

from functools import partial

from src.solver import det_solver as det_solver_module
from src.solver.det_solver import DetSolver

from D_FINE_N_Baseline.det_engine import train_one_epoch


class BaselineDetSolver(DetSolver):
    """Use the baseline engine without changing the repository's core solver."""

    def fit(self):
        accumulation = self.cfg.yaml_cfg.get("gradient_accumulation_steps", 4)
        original_train_one_epoch = det_solver_module.train_one_epoch
        det_solver_module.train_one_epoch = partial(
            train_one_epoch,
            gradient_accumulation_steps=accumulation,
        )
        try:
            return super().fit()
        finally:
            det_solver_module.train_one_epoch = original_train_one_epoch

