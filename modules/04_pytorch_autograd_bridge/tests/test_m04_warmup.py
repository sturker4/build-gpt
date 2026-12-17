"""Module 04, Task 0 — warm-up rep: tanh_backward from memory (mygpt/warmups/m04_tanh_backward.py).

Black-box style: the tests call ``tanh_backward`` with two positional inputs (the gradient
arriving at the tanh output, then the tanh output itself) and check only what comes back.

Expected values: hand arithmetic (shown in comments) and torch.autograd as the ORACLE
(torch 2.14.0, CPU). You may not use autograd in your file; the text scan enforces that.
"""

import importlib
import inspect

import pytest
import torch

from mygpt_support.testing import learner_attr

MOD = "mygpt.warmups.m04_tanh_backward"


def f(*args):
    return learner_attr(MOD, "tanh_backward", "M04 warm-up")(*args)


class TestWarmup:
    def test_written_from_memory(self):
        learner_attr(MOD, "tanh_backward", "M04 warm-up")  # "not written yet" until it exists
        src = inspect.getsource(importlib.import_module(MOD))
        forbidden = ["mlp_manual", "warmup import", "requires_grad", ".backward(", "autograd", "torch.func"]
        found = [s for s in forbidden if s in src]
        assert not found, (
            f"mygpt/warmups/m04_tanh_backward.py contains {found}. The warm-up is written from memory in this "
            "file (no import of your Module 03 module) with the hand-derived local derivative (no PyTorch "
            "autodiff). Remove them, also from comments."
        )

    def test_hand_example(self):
        # hand arithmetic in tests/fixtures/PROVENANCE.md
        h = torch.tensor([0.0, 0.5, -0.5, 0.9])
        dh = torch.tensor([2.0, 2.0, 4.0, 1.0])
        out = f(dh, h)
        exp = torch.tensor([2.0, 1.5, 3.0, 0.19])
        assert out.shape == (4,) and torch.allclose(out, exp, atol=1e-6), (
            f"tanh_backward({dh.tolist()}, {h.tolist()}) (upstream gradient, then tanh output): expected "
            f"{exp.tolist()}, observed {out}."
        )

    @pytest.mark.parametrize("dtype,atol", [(torch.float32, 1e-6), (torch.float64, 1e-14)])
    def test_matches_autograd(self, dtype, atol):
        g = torch.Generator().manual_seed(41)
        z = (torch.randn(32, 200, generator=g) * 2).to(dtype).requires_grad_(True)
        G = torch.randn(32, 200, generator=g).to(dtype)
        h = torch.tanh(z)
        (h * G).sum().backward()  # d(loss)/dh = G, so z.grad is the true dhpreact
        hd, Gc = h.detach().clone(), G.clone()
        out = f(Gc, hd)
        assert out.shape == (32, 200) and out.dtype == dtype, (
            f"inputs of shape (32, 200) and dtype {dtype}: the result must have the same shape and dtype; "
            f"observed {tuple(out.shape)} {out.dtype}"
        )
        d = (out - z.grad).abs().max().item()
        assert d < atol, (
            f"tanh_backward vs autograd: max diff {d:.2e} (tolerance {atol:.0e}, {dtype})."
            f""
        )
        assert torch.equal(hd, h.detach()) and torch.equal(Gc, G), "tanh_backward modified its inputs in place"
