"""Maintain the existing enhancement clock and the detector's optimizer clock."""
import torch

from src.misc import dist_utils
from src.optim import ModelEMA


class TaskEMA(ModelEMA):
    def __init__(self, source):
        self.__dict__.update(source.__dict__)
        self.detector_updates = 0
        self.detector_before_start = 0

    @torch.no_grad()
    def update(self, model, detector_step=True):
        enhancement_ready = self.before_start >= self.start
        if enhancement_ready:
            self.updates += 1
        else:
            self.before_start += 1
        detector_ready = detector_step and self.detector_before_start >= self.start
        if detector_step:
            if detector_ready:
                self.detector_updates += 1
            else:
                self.detector_before_start += 1
        state = dist_utils.de_parallel(model).state_dict()
        for key, value in self.module.state_dict().items():
            if not value.dtype.is_floating_point:
                continue
            if key.startswith("enhancer.") and enhancement_ready:
                decay = self.decay_fn(self.updates)
            elif key.startswith("detector.") and detector_ready:
                decay = self.decay_fn(self.detector_updates)
            else:
                continue
            value.mul_(decay)
            value.add_((1 - decay) * state[key].detach())

    def state_dict(self):
        state = super().state_dict()
        state.update(detector_updates=self.detector_updates,
                     before_start=self.before_start,
                     detector_before_start=self.detector_before_start)
        return state

    def load_state_dict(self, state, strict=True):
        super().load_state_dict(state, strict=strict)
        self.detector_updates = state.get("detector_updates", 0)
        self.before_start = state.get("before_start", 0)
        self.detector_before_start = state.get("detector_before_start", 0)
