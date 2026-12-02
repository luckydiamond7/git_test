"""Window tests run locally; actual optimizer equivalence needs the project torch environment."""
import copy
import importlib.util
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from E0_no_samregion.accumulation import window, validate_steps
HAS_TORCH = importlib.util.find_spec('torch') is not None


class WindowTests(unittest.TestCase):
    def test_duo_epoch_final_window(self):
        windows = [window(i, 833, 4) for i in range(833)]
        self.assertEqual(sum(boundary for _, boundary in windows), 209)
        self.assertEqual(windows[-1], (1, True))
        self.assertEqual(windows[:4], [(4, False), (4, False), (4, False), (4, True)])

    def test_truncated_smoke_window(self):
        self.assertEqual([window(i, 2, 4) for i in range(2)], [(2, False), (2, True)])

    def test_invalid_values(self):
        for value in (0, -1, 1.5, True, '4'):
            with self.assertRaises(ValueError):
                validate_steps(value)


@unittest.skipUnless(HAS_TORCH, 'PyTorch unavailable; actual optimizer checks must run on server')
class OptimizerTests(unittest.TestCase):
    def check_case(self, accumulation, limit=0):
        import torch
        from torch import nn
        from E0_no_samregion.joint_engine import train_one_epoch_joint

        class Joint(nn.Module):
            def __init__(self):
                super().__init__()
                self.enhancer = nn.Linear(1, 1)
                self.detector = nn.Linear(1, 1)
            def forward(self, x, targets=None, uie_inputs=None, **kwargs):
                return self.detector(self.enhancer(x)), self.enhancer(uie_inputs)

        class DetectionLoss(nn.Module):
            def forward(self, outputs, targets, **kwargs):
                return {'det': (outputs - torch.stack([t['y'] for t in targets])).square().mean()}

        class UIELoss(nn.Module):
            def set_epoch(self, epoch):
                pass
            def forward(self, outputs, targets, labels):
                loss = (outputs - targets).square().mean()
                return loss, loss, loss * 0, loss * 0, loss * 0, loss * 0

        class Counter:
            def __init__(self):
                self.count = 0
            def update(self, model):
                self.count += 1
            def step(self):
                self.count += 1

        torch.manual_seed(42)
        model = Joint()
        reference = copy.deepcopy(model)
        x = [torch.randn(2, 1) for _ in range(5)]
        y = [torch.randn(2, 1) for _ in range(5)]
        u = [torch.randn(2, 1) for _ in range(5)]
        v = [torch.randn(2, 1) for _ in range(5)]
        det = [(a, [{'y': b[0]}, {'y': b[1]}]) for a, b in zip(x, y)]
        paired = [(a, b, torch.ones(2), ['a', 'b']) for a, b in zip(u, v)]
        optimizer = torch.optim.SGD(model.parameters(), lr=.01)
        ref_optimizer = torch.optim.SGD(reference.parameters(), lr=.01)
        ema, warmup = Counter(), Counter()
        stats = train_one_epoch_joint(model, DetectionLoss(), det, paired, UIELoss(),
                                     optimizer, torch.device('cpu'), 0,
                                     gradient_accumulation_steps=accumulation,
                                     max_train_steps=limit, ema=ema, lr_warmup_scheduler=warmup)
        n = min(limit, len(x)) if limit > 0 else len(x)
        for start in range(0, n, accumulation):
            end = min(start + accumulation, n)
            ref_optimizer.zero_grad()
            out, enhanced = reference(torch.cat(x[start:end]), uie_inputs=torch.cat(u[start:end]))
            loss = (out - torch.cat(y[start:end])).square().mean() + (enhanced - torch.cat(v[start:end])).square().mean()
            loss.backward()
            ref_optimizer.step()
        for a, b in zip(model.parameters(), reference.parameters()):
            torch.testing.assert_close(a, b, atol=1e-6, rtol=1e-5)
        expected = (n + accumulation - 1) // accumulation
        self.assertEqual(stats['optimizer_updates'], expected)
        self.assertEqual((ema.count, warmup.count), (expected, expected))

    def test_accumulate_four_and_partial_tail(self):
        self.check_case(4)

    def test_single_step_reference(self):
        self.check_case(1)

    def test_smoke_limit_flushes(self):
        self.check_case(4, 2)


if __name__ == '__main__':
    unittest.main()
