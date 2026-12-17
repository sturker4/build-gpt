"""Module 07, Task 0 — warm-up rep: your Module 04 Linear from memory (mygpt/warmups/m07_linear.py).

Expected values: hand arithmetic (in comments) and torch.nn.Linear as the ORACLE given the
transposed weight (torch 2.14.0, CPU). Your file may not use the built-in layer.
"""

import importlib
import inspect

import pytest
import torch
import torch.nn as nn

from mygpt_support.testing import learner_attr

MOD = "mygpt.warmups.m07_linear"


def Linear(*args, **kwargs):
    return learner_attr(MOD, "Linear", "M07 warm-up")(*args, **kwargs)


class TestWarmup:
    def test_written_from_memory(self):
        learner_attr(MOD, "Linear", "M07 warm-up")  # "not written yet" until it exists
        src = inspect.getsource(importlib.import_module(MOD))
        forbidden = ["mlp_torch", "lm_warmup", "nn.Linear", "F.linear", "functional.linear"]
        found = [s for s in forbidden if s in src]
        assert not found, (
            f"mygpt/warmups/m07_linear.py contains {found}. The warm-up is written from memory (no import of "
            "your Module 04 file) and without the built-in linear layer. Remove them, also from comments."
        )

    def test_parameters_and_shapes(self):
        lin = Linear(30, 200)
        assert isinstance(lin, nn.Module), "Linear must subclass nn.Module (call super().__init__() first)"
        assert isinstance(lin.weight, nn.Parameter) and tuple(lin.weight.shape) == (30, 200), (
            f"weight must be an nn.Parameter of shape (fan_in, fan_out) = (30, 200); observed "
            f"{type(lin.weight).__name__} {tuple(lin.weight.shape)}."
        )
        assert isinstance(lin.bias, nn.Parameter) and tuple(lin.bias.shape) == (200,), (
            f"bias must be an nn.Parameter of shape (200,); observed {type(lin.bias).__name__}"
        )
        assert torch.equal(lin.bias.detach(), torch.zeros(200)), "bias must start at zeros"
        assert len(list(lin.parameters())) == 2, "expected exactly 2 registered parameters"
        nob = Linear(3, 2, bias=False)
        assert nob.bias is None and len(list(nob.parameters())) == 1, (
            "Linear(3, 2, bias=False) must store bias = None and register only the weight"
        )

    def test_default_init(self):
        torch.manual_seed(0)
        s = Linear(400, 300).weight.std().item()
        # randn / sqrt(400) has std 1/20 = 0.05; band from 120,000 samples
        assert 0.0475 <= s <= 0.0525, (
            f"weight std for fan_in 400 should be about 1/sqrt(400) = 0.05; observed {s:.4f}."
        )

    def test_hand_example(self):
        lin = Linear(2, 3)
        with torch.no_grad():
            lin.weight.copy_(torch.tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]))
            lin.bias.copy_(torch.tensor([0.5, 0.0, -1.0]))
        out = lin(torch.tensor([[1.0, 1.0]]))
        # [1, 1] @ [[1,2,3],[4,5,6]] = [5, 7, 9]; + [0.5, 0, -1] = [5.5, 7, 8]
        assert torch.allclose(out, torch.tensor([[5.5, 7.0, 8.0]])), (
            f"expected [[5.5, 7.0, 8.0]] (x @ weight + bias), observed {out}."
        )

    @pytest.mark.parametrize("bias", [True, False])
    def test_matches_builtin_linear_3d(self, bias):
        lin = Linear(6, 4, bias=bias)
        ref = nn.Linear(6, 4, bias=bias)
        with torch.no_grad():
            ref.weight.copy_(lin.weight.T)  # built-in layout is (fan_out, fan_in)
            if bias:
                lin.bias.copy_(torch.randn(4))
                ref.bias.copy_(lin.bias)
        x = torch.randn(2, 5, 6)
        out = lin(x)
        assert out.shape == (2, 5, 4), f"expected (B, T, fan_out) = (2, 5, 4); observed {tuple(out.shape)}"
        assert torch.allclose(out, ref(x), atol=1e-6), (
            f"output differs from nn.Linear holding the transposed weight (bias={bias})."
        )

    def test_gradients_match_builtin_linear(self):
        lin = Linear(5, 3)
        ref = nn.Linear(5, 3)
        with torch.no_grad():
            lin.bias.copy_(torch.randn(3))
            ref.weight.copy_(lin.weight.T)
            ref.bias.copy_(lin.bias)
        x = torch.randn(7, 5)
        g = torch.randn(7, 3)
        (lin(x) * g).sum().backward()
        (ref(x) * g).sum().backward()
        assert lin.weight.grad is not None and lin.bias.grad is not None, "parameters received no gradient"
        assert torch.allclose(lin.weight.grad, ref.weight.grad.T, atol=1e-6), "weight gradient differs from nn.Linear's"
        assert torch.allclose(lin.bias.grad, ref.bias.grad, atol=1e-6), "bias gradient differs from nn.Linear's"
