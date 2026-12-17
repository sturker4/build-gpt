"""Module 08, Task 0 — warm-up rep: Module 07's single-head causal attention from memory
(mygpt/warmups/m08_single_head.py).

Expected values: Module 07's hand example (arithmetic in comments) and
torch.nn.functional.scaled_dot_product_attention(..., is_causal=True) as the ORACLE
(torch 2.14.0, CPU), computed before the test blocks it for your code.
"""

import importlib
import inspect

import pytest
import torch
import torch.nn.functional as F

from mygpt_support.testing import learner_attr

MOD = "mygpt.warmups.m08_single_head"


def attn(*args):
    return learner_attr(MOD, "causal_attention_single_head", "M08 warm-up")(*args)


def _forbid_sdpa(monkeypatch):
    def boom(*a, **k):
        raise AssertionError("the warm-up called F.scaled_dot_product_attention; write the computation yourself.")

    monkeypatch.setattr(F, "scaled_dot_product_attention", boom)


class TestWarmup:
    def test_written_from_memory(self):
        learner_attr(MOD, "causal_attention_single_head", "M08 warm-up")  # "not written yet" until it exists
        src = inspect.getsource(importlib.import_module(MOD))
        forbidden = ["mygpt", "attention import", "scaled_dot_product_attention"]
        found = [s for s in forbidden if s in src]
        assert not found, (
            f"mygpt/warmups/m08_single_head.py contains {found}. The warm-up is written from memory: no import of "
            "your Module 07 file and no fused library attention. Remove them, also from comments."
        )

    def test_hand_example(self, monkeypatch):
        _forbid_sdpa(monkeypatch)
        q = torch.tensor([[[1.0, 0.0], [1.0, 1.0], [0.0, 2.0]]])
        k = torch.tensor([[[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]]])
        v = torch.tensor([[[1.0, 0.0], [0.0, 1.0], [2.0, 2.0]]])
        y = attn(q, k, v)
        # scores q k^T = [[1,0,1],[1,1,2],[0,2,2]] / sqrt(2); causal mask keeps s <= t
        # row 0 -> [1,0,0] -> [1, 0];  row 1 -> [0.5,0.5,0] -> [0.5, 0.5]
        # row 2: [0, 1.414214, 1.414214], e = exp(1.414214) = 4.113250, weights [1,e,e]/(1+2e)
        #        = [0.108383, 0.445808, 0.445808] -> [1.000000, 1.337425]
        expected = torch.tensor([[[1.0, 0.0], [0.5, 0.5], [1.0, 1.337425]]])
        assert y.shape == (1, 3, 2), f"expected (B, T, hs) = (1, 3, 2); observed {tuple(y.shape)}"
        assert torch.allclose(y, expected, atol=1e-5), (
            f"hand example: expected\n{expected}\nobserved\n{y}\nRow 2 = [1.0, 1.4049] means the 1/sqrt(hs) scale is "
            f"missing; row 0 != [1, 0] means the mask is missing, reversed or applied after softmax."
        )

    @pytest.mark.parametrize("shape", [(4, 16, 8), (2, 1, 4), (1, 9, 32)])
    def test_matches_sdpa_oracle(self, shape, monkeypatch):
        g = torch.Generator().manual_seed(sum(shape))
        q, k, v = (torch.randn(*shape, generator=g) for _ in range(3))
        expected = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        copies = [t.clone() for t in (q, k, v)]
        _forbid_sdpa(monkeypatch)
        y = attn(q, k, v)
        assert y.shape == shape and y.dtype == torch.float32, f"expected {shape} float32; observed {tuple(y.shape)} {y.dtype}"
        d = (y - expected).abs().max().item()
        assert torch.allclose(y, expected, atol=1e-6, rtol=1e-5), (
            f"differs from F.scaled_dot_product_attention(q, k, v, is_causal=True) for shape {shape}: max abs diff "
            f"{d:.2e}."
        )
        assert all(torch.equal(a, b) for a, b in zip((q, k, v), copies)), "q, k or v was modified in place"

    def test_causality(self, monkeypatch):
        _forbid_sdpa(monkeypatch)
        g = torch.Generator().manual_seed(3)
        q, k, v = (torch.randn(2, 7, 4, generator=g, dtype=torch.float64) for _ in range(3))
        y = attn(q, k, v)
        q2, k2, v2 = (t.clone() for t in (q, k, v))
        for t in (q2, k2, v2):
            t[:, 3:] += 10 * torch.randn(2, 4, 4, generator=g, dtype=torch.float64)
        y2 = attn(q2, k2, v2)
        assert torch.allclose(y[:, :3], y2[:, :3], atol=1e-10), (
            f"changing positions >= 3 changed outputs at positions < 3: the future leaked."
        )
