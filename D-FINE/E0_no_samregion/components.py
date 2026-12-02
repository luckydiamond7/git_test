"""Policy-only changes: parameter names/shapes remain identical to Ours_6."""
import torch
from D_FINE_N_UIE_Ours_6.components import JointUIEDetector
from D_FINE_N_UIE_Ours_6.uie_objective import SAMEnhancementLoss


def single_region(images):
    return torch.ones((images.shape[0], *images.shape[-2:]),
                      dtype=torch.long, device=images.device)


class AblationDetector(JointUIEDetector):
    def __init__(self, enhancer, detector, experiment, **kwargs):
        super().__init__(enhancer, detector, **kwargs)
        if experiment not in ('E0', 'E1', 'E2'):
            raise ValueError(experiment)
        self.experiment = experiment  # no registered parameter or buffer

    def forward(self, samples, targets=None, uie_inputs=None, joint_train=False,
                sam_labels=None, uie_labels=None):
        if self.experiment == 'E0':
            sam_labels = single_region(samples)
            if uie_inputs is not None:
                uie_labels = single_region(uie_inputs)
        return super().forward(samples, targets, uie_inputs, joint_train,
                               sam_labels, uie_labels)


class GlobalOnlyLoss(SAMEnhancementLoss):
    """Keep exactly the historical global terms; never call RegionLoss.forward."""
    def __init__(self, device, vgg_weight=1.):
        super().__init__(device, region_weight=0., vgg_weight=vgg_weight)

    def forward(self, prediction, target, labels):
        _, mse, vgg, structural = self.global_loss(prediction, target)
        total = mse + structural + self.vgg_weight * vgg
        zero = total.new_zeros(())
        return total, mse, vgg, structural, zero, zero
