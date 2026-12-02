"""Synthetic baseline equivalence and detection-to-SAM gradient check (no datasets/downloads)."""
import sys
from pathlib import Path
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from D_FINE_N_UIE_Ours_Baseline_join.config import JointYAMLConfig as YAMLConfig
from D_FINE_N_UIE_Ours_Baseline_join import region_data
from D_FINE_N_UIE_Ours_Baseline_join.components import JointUIEDetector
from D_FINE_N_UIE_Ours_Baseline_join.sam_region_enhance_net import SAMRegionEnhanceNet


def main():
    torch.set_num_threads(2)
    torch.manual_seed(0)
    folder = Path(__file__).resolve().parent
    cfg = YAMLConfig(str(folder / 'dfine_hgnetv2_n_duo.yml'))
    cfg.yaml_cfg['HGNetv2']['pretrained'] = False
    reference = YAMLConfig(str(ROOT / 'D_FINE_N_Baseline/dfine_hgnetv2_n_duo_baseline.yml'))
    reference.yaml_cfg['HGNetv2']['pretrained'] = False
    detector = cfg.model
    assert type(detector.backbone).__name__ == 'HGNetv2'
    assert type(detector.encoder).__name__ == 'HybridEncoder'
    assert type(detector.decoder).__name__ == 'DFINETransformer'
    expected = reference.model.state_dict()
    assert {k: v.shape for k, v in detector.state_dict().items()} == {k: v.shape for k, v in expected.items()}
    assert type(cfg.criterion) is type(reference.criterion)
    model = JointUIEDetector(SAMRegionEnhanceNet(width=8), detector, preview_count=0).train()
    # The original two-scale decoder selects 300 queries: 128x128 gives only 80 cells.
    images = torch.rand(2, 3, 320, 320)
    labels = torch.ones(2, 320, 320, dtype=torch.long)
    targets = [dict(boxes=torch.tensor([[.5, .5, .3, .3]]), labels=torch.tensor([0]), sam_labels=labels[i]) for i in range(2)]
    outputs = model(images, targets)
    loss = sum(cfg.criterion(outputs, targets).values())
    loss.backward()
    grads = [p.grad for p in model.enhancer.parameters() if p.grad is not None]
    assert grads and all(torch.isfinite(g).all() for g in grads)
    assert sum(g.abs().sum().item() for g in grads) > 0
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-5)
    before = [p.detach().clone() for p in model.enhancer.parameters()]
    optimizer.step()
    assert any(not torch.equal(old, new) for old, new in zip(before, model.enhancer.parameters()))
    print('PASS: baseline architecture/criterion preserved; finite detection gradients reach and update SAM.')


if __name__ == '__main__':
    main()
