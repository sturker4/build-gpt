"""Module 03, Task 0 — warm-up rep: bigram_loss_and_grad from memory
(mygpt/warmups/m03_bigram_grad.py).

Same contract as Module 02's function. Expected values: hand arithmetic (Module 02 notebook §9,
shown in comments) and torch.autograd / torch.nn.functional.cross_entropy as ORACLES
(torch 2.14.0, CPU). You may not use the oracles in your file; the text scan enforces that.
"""

import inspect
import math

import pytest
import torch
import torch.nn.functional as F

from mygpt_support.testing import learner_attr

MOD = "mygpt.warmups.m03_bigram_grad"


def f(*args):
    return learner_attr(MOD, "bigram_loss_and_grad", "M03 warm-up")(*args)


class TestWarmup:
    def test_written_from_memory(self):
        import importlib

        learner_attr(MOD, "bigram_loss_and_grad", "M03 warm-up")  # "not written yet" until it exists
        src = inspect.getsource(importlib.import_module(MOD))
        forbidden = [
            "warmup.bigram", "warmup import", "requires_grad", ".backward(", "autograd", "torch.func",
            "functional", "cross_entropy", ".softmax(", "torch.softmax", "log_softmax", "nll_loss",
        ]
        found = [s for s in forbidden if s in src]
        assert not found, (
            f"mygpt/warmups/m03_bigram_grad.py contains {found}. The warm-up is written from memory in "
            "this file (no import of your Module 02 module) with a hand-derived gradient (no PyTorch "
            "autodiff, no ready-made softmax/cross-entropy). Remove them, also from comments."
        )

    def test_two_class_hand_example(self):
        # Module 02 notebook §9: W = [[0, ln 3], [0, 0]], xs = [0, 1], ys = [1, 0]
        # ex 0: p = [0.25, 0.75], loss -ln 0.75 = 0.287682 ; ex 1: p = [0.5, 0.5], loss ln 2 = 0.693147
        # mean 0.490415 ; dlogits = [[0.25, -0.25], [-0.5, 0.5]] / 2 ; xenc = identity -> dW = dlogits
        W = torch.tensor([[0.0, math.log(3.0)], [0.0, 0.0]])
        loss, dW = f(W, torch.tensor([0, 1]), torch.tensor([1, 0]))
        assert loss.shape == () and abs(loss.item() - 0.490415) < 1e-5, (
            f"loss: expected 0.490415 (0-D), observed {loss}."
        )
        expected = torch.tensor([[0.125, -0.125], [-0.25, 0.25]])
        assert dW.shape == (2, 2) and torch.allclose(dW, expected, atol=1e-6), (
            f"dW: expected\n{expected}\nobserved\n{dW}\nCheck the 1/N, the sign, and probs - one_hot. "
            f""
        )

    @pytest.mark.parametrize("dtype,atol", [(torch.float32, 1e-6), (torch.float64, 1e-12)])
    def test_matches_autograd(self, dtype, atol):
        g = torch.Generator().manual_seed(31)
        W = torch.randn(6, 6, generator=g).to(dtype)
        xs, ys = torch.randint(0, 6, (20,), generator=g), torch.randint(0, 6, (20,), generator=g)
        loss, dW = f(W.clone(), xs, ys)
        assert loss.dtype == dtype and dW.dtype == dtype, (
            f"with W in {dtype}, loss and dW must be {dtype}; observed {loss.dtype}, {dW.dtype}. "
            f"Build the one-hot matrix in W's dtype."
        )
        Wr = W.clone().requires_grad_(True)
        ref = F.cross_entropy(Wr[xs], ys)
        ref.backward()
        assert abs(loss.item() - ref.item()) < atol * 10, f"loss {loss.item():.8f} vs oracle {ref.item():.8f}"
        diff = (dW - Wr.grad).abs().max().item()
        assert diff < atol, (
            f"dW differs from autograd by {diff:.3e} (tolerance {atol:.0e}, {dtype}). Rows that occur several "
            f"times in xs must SUM their examples' dlogits."
        )

    def test_large_logits_and_W_untouched(self):
        W = torch.tensor([[1000.0, 1001.0, 1002.0], [0.0, 0.0, 0.0], [-1000.0, 0.0, 1000.0]])
        before = W.clone()
        loss, dW = f(W, torch.tensor([0, 2, 1]), torch.tensor([0, 2, 1]))
        assert torch.isfinite(loss) and torch.isfinite(dW).all(), (
            f"logits near 1000 gave non-finite loss {loss} or dW; subtract each row's max before exp. "
            f""
        )
        assert torch.equal(W, before), "bigram_loss_and_grad modified W in place; it must only read it"
