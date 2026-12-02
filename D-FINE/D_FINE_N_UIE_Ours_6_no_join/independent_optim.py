"""Disjoint AdamW optimizers, with the original per-task LR settings preserved."""
import copy


def split_optimizers(configured_optimizer, model):
    enhancer_groups = []
    detector_groups = []
    for group in configured_optimizer.param_groups:
        target = enhancer_groups if group.get("joint_uie") else detector_groups
        target.append(dict(group))
    if len(enhancer_groups) != 1 or not detector_groups:
        raise ValueError("Expected one enhancement group and detector groups")
    module = model.module if hasattr(model, "module") else model
    enhancer_ids = {id(p) for p in module.enhancer.parameters() if p.requires_grad}
    detector_ids = {id(p) for p in module.detector.parameters() if p.requires_grad}
    grouped_uie = [id(p) for g in enhancer_groups for p in g["params"]]
    grouped_det = [id(p) for g in detector_groups for p in g["params"]]
    if (set(grouped_uie) != enhancer_ids or set(grouped_det) != detector_ids
            or enhancer_ids & detector_ids
            or len(grouped_uie) != len(enhancer_ids)
            or len(grouped_det) != len(detector_ids)):
        raise RuntimeError("Independent optimizers must partition all trainable parameters")
    cls = type(configured_optimizer)
    detector = cls(detector_groups, **configured_optimizer.defaults)
    enhancer = cls(enhancer_groups, **configured_optimizer.defaults)
    return detector, enhancer


def mirror_schedules(optimizer, scheduler, warmup, yaml_cfg):
    scheduler_options = copy.deepcopy(yaml_cfg["lr_scheduler"])
    scheduler_options.pop("type")
    independent_scheduler = type(scheduler)(optimizer, **scheduler_options)
    independent_warmup = None
    if warmup is not None:
        options = copy.deepcopy(yaml_cfg["lr_warmup_scheduler"])
        options.pop("type")
        independent_warmup = type(warmup)(independent_scheduler, **options)
    return independent_scheduler, independent_warmup
