"""Static configuration checks that do not start training or allocate a GPU."""

import os
import sys

import torch

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)

from D_FINE_N_Baseline.det_engine import train_one_epoch  # noqa: E402
from src.core import YAMLConfig  # noqa: E402


CONFIGS = {
    "dfine_hgnetv2_n_duo_baseline.yml": 4,
    "dfine_hgnetv2_n_duo_accum1.yml": 1,
    "dfine_hgnetv2_n_duo_accum2.yml": 2,
    "dfine_hgnetv2_n_duo_accum8.yml": 8,
}


def main():
    base_dir = os.path.dirname(os.path.abspath(__file__))
    for name, expected_accumulation in CONFIGS.items():
        path = os.path.join(base_dir, name)
        cfg = YAMLConfig(path)
        assert cfg.epochs == 100
        assert cfg.yaml_cfg["train_dataloader"]["total_batch_size"] == 8
        assert cfg.yaml_cfg["val_dataloader"]["total_batch_size"] == 16
        assert cfg.yaml_cfg["gradient_accumulation_steps"] == expected_accumulation
        assert "D_FINE_N_Baseline" in cfg.output_dir
        print(
            f"PASS {name}: epochs=100, train_bs=8, val_bs=16, "
            f"accumulation={expected_accumulation}, output={cfg.output_dir}"
        )

    # Five micro-batches at accumulation=2 must execute exactly two updates
    # and ignore the final incomplete micro-batch.
    model = torch.nn.Linear(1, 1)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
    original_step = optimizer.step
    counters = {"optimizer": 0, "ema": 0, "warmup": 0}

    def counted_optimizer_step(*args, **kwargs):
        counters["optimizer"] += 1
        return original_step(*args, **kwargs)

    class Counter:
        def __init__(self, name):
            self.name = name

        def step(self):
            counters[self.name] += 1

        def update(self, _model):
            counters[self.name] += 1

    class Criterion(torch.nn.Module):
        def forward(self, outputs, targets, **metas):
            del targets, metas
            return {"loss_mock": outputs["value"].sum()}

    class Model(torch.nn.Module):
        def __init__(self, linear):
            super().__init__()
            self.linear = linear

        def forward(self, samples, targets=None):
            del targets
            return {"value": self.linear(samples)}

    optimizer.step = counted_optimizer_step
    data_loader = [
        (torch.ones(1, 1), [{"labels": torch.zeros(1)}])
        for _ in range(5)
    ]
    train_one_epoch(
        Model(model),
        Criterion(),
        data_loader,
        optimizer,
        torch.device("cpu"),
        epoch=0,
        use_wandb=False,
        gradient_accumulation_steps=2,
        ema=Counter("ema"),
        lr_warmup_scheduler=Counter("warmup"),
        print_freq=100,
    )
    assert counters == {"optimizer": 2, "ema": 2, "warmup": 2}, counters
    print("PASS accumulation engine: 5 micro-batches -> 2 optimizer/EMA/warmup updates")


if __name__ == "__main__":
    main()
