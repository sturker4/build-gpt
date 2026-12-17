"""Module 01, Task 0 — warm-up rep: softmax from memory (mygpt/warmups/m01_softmax.py).

Expected numbers are hand-computed (arithmetic in comments, identical to Module 00) and
checked against torch.nn.functional.softmax (torch 2.14.0, CPU, float32), which is used
here only as an ORACLE. You may not use it in your file; ``test_no_forbidden_primitives``
enforces that.
"""

import inspect

import torch
import torch.nn.functional as F

from mygpt_support.testing import learner_attr

MOD = "mygpt.warmups.m01_softmax"


def _softmax():
    return learner_attr(MOD, "softmax", "M01")


class TestWarmup:
    def test_no_forbidden_primitives(self):
        import importlib

        _softmax()  # fails with "not written yet" until softmax exists
        src = inspect.getsource(importlib.import_module(MOD))
        forbidden = [
            "F.softmax", "torch.softmax", ".softmax(", ".log_softmax(", "torch.special",
            "Softmax(", "nn.Softmax", "functional",
        ]
        found = [s for s in forbidden if s in src]
        assert not found, (
            f"mygpt/warmups/m01_softmax.py contains {found}. The warm-up is softmax from basic "
            "tensor operations (exp, max, sum, broadcasting); PyTorch's ready-made softmax is "
            "only an oracle in the tests. Remove the forbidden text (also from comments)."
        )

    def test_hand_example_1d(self):
        # e^1 = 2.718282, e^2 = 7.389056, e^3 = 20.085537, sum = 30.192875
        out = _softmax()(torch.tensor([1.0, 2.0, 3.0]), dim=0)
        expected = torch.tensor([0.090031, 0.244728, 0.665241])
        assert out.shape == (3,), f"expected shape (3,), observed {tuple(out.shape)}"
        assert torch.allclose(out, expected, atol=1e-5), (
            f"softmax([1, 2, 3]): expected {expected.tolist()}, observed {out.tolist()}."
        )

    def test_dim0_and_last_dim(self):
        x = torch.tensor([[1.0, 2.0, 3.0], [1.0, 0.0, -1.0]])
        # dim=0: columns compete. col1 [2, 0] -> e^2/(e^2+1) = 0.880797 ; col2 [3, -1] -> 0.982014
        expected0 = torch.tensor([[0.5, 0.880797, 0.982014], [0.5, 0.119203, 0.017986]])
        # dim=-1: rows compete. row 1 [1, 0, -1] is row 0 reversed.
        expected1 = torch.tensor([[0.090031, 0.244728, 0.665241], [0.665241, 0.244728, 0.090031]])
        out0, out1 = _softmax()(x, dim=0), _softmax()(x, dim=-1)
        assert torch.allclose(out0, expected0, atol=1e-5), (
            f"softmax(x, dim=0) should make every COLUMN sum to 1.\n  expected\n{expected0}\n  observed\n{out0}\n"
            f""
        )
        assert torch.allclose(out1, expected1, atol=1e-5), (
            f"softmax(x, dim=-1) should make every ROW sum to 1.\n  expected\n{expected1}\n  observed\n{out1}"
        )

    def test_btc_matches_oracle(self):
        x = torch.randn(2, 3, 4, generator=torch.Generator().manual_seed(2))
        out = _softmax()(x, dim=-1)
        oracle = F.softmax(x, dim=-1)
        assert out.shape == (2, 3, 4), f"expected shape (2, 3, 4), observed {tuple(out.shape)}"
        assert torch.allclose(out, oracle, atol=1e-6), (
            f"softmax on (2, 3, 4) along dim=-1 differs from the oracle; max |diff| = "
            f"{(out - oracle).abs().max().item():.3e}."
        )

    def test_large_inputs_stay_finite(self):
        out = _softmax()(torch.tensor([1001.0, 1002.0, 1003.0]), dim=0)
        assert torch.isfinite(out).all(), (
            f"softmax([1001, 1002, 1003]) gave non-finite values {out.tolist()}: exp overflowed. "
            f""
        )
        assert torch.allclose(out, torch.tensor([0.090031, 0.244728, 0.665241]), atol=1e-5), (
            f"softmax([1001, 1002, 1003]) should equal softmax([1, 2, 3]); observed {out.tolist()}"
        )
