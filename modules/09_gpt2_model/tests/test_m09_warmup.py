"""Module 09, Task 0 — warm-up rep: Module 08's LayerNorm from memory (mygpt/warmups/m09_layernorm.py).

Expected values: Module 08's hand example (arithmetic in comments) and torch.nn.LayerNorm /
F.layer_norm as the ORACLE (torch 2.14.0, CPU), computed before the test blocks them for your code.
"""

import importlib
import inspect

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from mygpt_support.testing import learner_attr

MOD = "mygpt.warmups.m09_layernorm"


def LN():
    return learner_attr(MOD, "LayerNorm", "M09 warm-up")


def _forbid(monkeypatch):
    def boom(*a, **k):
        raise AssertionError("the warm-up called the library's layer norm; write the computation yourself.")

    monkeypatch.setattr(F, "layer_norm", boom)
    monkeypatch.setattr(torch, "layer_norm", boom)


class TestWarmup:
    def test_written_from_memory(self):
        LN()
        src = inspect.getsource(importlib.import_module(MOD))
        found = [s for s in ("mygpt", "layer_norm", "nn.LayerNorm") if s in src.split('"""')[-1]]
        assert not found, (
            f"mygpt/warmups/m09_layernorm.py contains {found} in its code. The warm-up is written from memory: no "
            "import of your Module 08 file and no library layer norm."
        )

    def test_parameters_and_bias_false(self):
        ln = LN()(6)
        assert isinstance(ln, nn.Module), "LayerNorm must subclass nn.Module"
        assert {n for n, _ in ln.named_parameters()} == {"weight", "bias"}, "expected parameters weight and bias"
        assert torch.equal(ln.weight.detach(), torch.ones(6)) and torch.equal(ln.bias.detach(), torch.zeros(6)), (
            "weight starts at ones, bias at zeros"
        )
        ln2 = LN()(6, bias=False)
        assert ln2.bias is None and [n for n, _ in ln2.named_parameters()] == ["weight"], (
            "bias=False: self.bias is None and only weight is registered"
        )

    def test_hand_example(self, monkeypatch):
        _forbid(monkeypatch)
        out = LN()(4)(torch.tensor([1.0, 2.0, 3.0, 4.0]))
        # mean 2.5; biased var (2.25+0.25+0.25+2.25)/4 = 1.25; sqrt(1.25 + 1e-5) = 1.1180384
        expected = torch.tensor([-1.341635, -0.447212, 0.447212, 1.341635])
        assert torch.allclose(out, expected, atol=1e-5), (
            f"LayerNorm of [1, 2, 3, 4]: expected {expected.tolist()}, observed {out.tolist()}. "
            "[-1.1619, -0.3873, ...] means the unbiased variance."
        )
        assert torch.equal(LN()(4)(torch.full((1, 4), 5.0)), torch.zeros(1, 4)), "a constant vector must give exact zeros"

    @pytest.mark.parametrize("shape", [(2, 5, 16), (3, 7)])
    def test_matches_nn_layernorm(self, shape, monkeypatch):
        g = torch.Generator().manual_seed(sum(shape))
        C = shape[-1]
        x = 3.0 * torch.randn(*shape, generator=g) + 1.0
        ref = nn.LayerNorm(C)
        ln = LN()(C)
        with torch.no_grad():
            ref.weight.copy_(1 + 0.5 * torch.randn(C, generator=g))
            ref.bias.copy_(0.5 * torch.randn(C, generator=g))
            ln.weight.copy_(ref.weight)
            ln.bias.copy_(ref.bias)
            expected = ref(x)
        _forbid(monkeypatch)
        out = ln(x)
        assert out.shape == x.shape
        d = (out - expected).abs().max().item()
        assert torch.allclose(out, expected, atol=1e-5), f"differs from nn.LayerNorm({C}) by {d:.2e} for shape {shape}"
