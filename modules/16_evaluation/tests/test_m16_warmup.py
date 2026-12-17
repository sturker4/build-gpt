"""Module 16, Task 0 — warm-up rep: Module 00's cross_entropy from memory (mygpt/warmups/m16_cross_entropy.py).

Expected values: hand arithmetic in comments (ln 4, the 1000-logit case) and torch.nn.functional.cross_entropy as
the ORACLE (torch 2.14.0, CPU), computed before the test blocks the library losses for your code.
"""

import importlib
import inspect
import math

import pytest
import torch
import torch.nn.functional as F

from mygpt_support.testing import learner_attr

MOD = "mygpt.warmups.m16_cross_entropy"


def ce():
    return learner_attr(MOD, "cross_entropy", "M16 warm-up")


def _forbid(monkeypatch):
    def boom(*a, **k):
        raise AssertionError("the warm-up called a ready-made loss / log-softmax; write the computation yourself.")

    for mod, name in ((F, "cross_entropy"), (F, "nll_loss"), (F, "log_softmax"), (torch, "log_softmax")):
        monkeypatch.setattr(mod, name, boom)


class TestWarmup:
    def test_written_from_memory(self):
        ce()
        src = inspect.getsource(importlib.import_module(MOD))
        code = src.split('"""')[-1]
        found = [s for s in ("mygpt", "foundations") if s in code]
        assert not found, (
            f"mygpt/warmups/m16_cross_entropy.py contains {found} in its code. The warm-up is written from memory, "
            "without importing your Module 00 file."
        )

    def test_hand_examples(self, monkeypatch):
        _forbid(monkeypatch)
        out = ce()(torch.zeros(1, 4), torch.tensor([2]))
        # all four scores equal -> probability 1/4 -> loss ln 4 = 1.386294
        assert out.dim() == 0, f"expected a scalar (0-dim) tensor, observed shape {tuple(out.shape)}"
        assert abs(out.item() - math.log(4)) < 1e-5, (
            f"cross_entropy(zeros(1, 4), [2]): expected ln 4 = 1.3863, observed {out.item():.4f}."
        )
        # two rows: [ln 2, 0] -> probs [2/3, 1/3]; target 0 -> -ln(2/3) = 0.405465; row 2 = zeros(2), target 1 -> ln 2
        out = ce()(torch.tensor([[math.log(2), 0.0], [0.0, 0.0]]), torch.tensor([0, 1]))
        expected = (-math.log(2 / 3) + math.log(2)) / 2  # 0.549306: the MEAN over rows
        assert abs(out.item() - expected) < 1e-5, (
            f"two-row example: expected the mean {expected:.6f}, observed {out.item():.6f} (the sum would be "
            f"{2 * expected:.6f})."
        )

    def test_large_logits_are_stable(self, monkeypatch):
        _forbid(monkeypatch)
        out = ce()(torch.tensor([[1000.0, 0.0]]), torch.tensor([1]))
        # log-sum-exp = 1000 + ln(1 + e^-1000) = 1000.0; minus the target's score 0 -> 1000.0
        assert torch.isfinite(out) and abs(out.item() - 1000.0) < 1e-3, (
            f"logits [1000, 0], target 1: expected 1000.0, observed {out.item()}. inf/nan means the row maximum was "
            f"not subtracted before exp."
        )

    @pytest.mark.parametrize("n,v", [(5, 7), (32, 50)])
    def test_matches_library(self, n, v, monkeypatch):
        g = torch.Generator().manual_seed(n * 100 + v)
        logits = 4 * torch.randn(n, v, generator=g)
        targets = torch.randint(0, v, (n,), generator=g)
        expected = F.cross_entropy(logits, targets).item()
        _forbid(monkeypatch)
        got = ce()(logits, targets).item()
        assert abs(got - expected) < 1e-5, f"({n}, {v}) random case: F.cross_entropy gives {expected:.6f}, yours {got:.6f}"
