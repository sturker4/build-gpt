"""Module 07 tests for mygpt/model/attention.py.

Where the expected values come from (details in tests/fixtures/PROVENANCE.md):
1. A hand-checkable T=3, hs=2 example, with the arithmetic in comments.
2. torch.nn.functional.scaled_dot_product_attention(..., is_causal=True) as the ORACLE for
   the single-head function (torch 2.14.0, CPU). Your manual code may not call it.
3. Hugging Face transformers 5.19.0 GPT2Attention (n_embd=32, n_head=4) run privately on a
   fixed input with random weights: tests/fixtures/m07_hf_gpt2attention.pt. HF stores its
   projection weights as Conv1D (fan_in, fan_out); the fixture already holds them in
   nn.Linear layout (fan_out, fan_in), i.e. transposed.
4. Invariants: causality, rows of weights sum to 1 with zeros above the diagonal, T = 1,
   n_head = 1 equals the single-head function, mask not in state_dict, dropout behavior,
   parameter count, agreement of the manual and flash paths.

Configs are plain types.SimpleNamespace objects with the GPTConfig field names, so this
module does not depend on Module 09. Learner names are fetched inside each test with
``learner_attr`` so a name you have not written yet fails with "not written yet".
"""

import importlib
import inspect
import io
import tokenize
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from mygpt_support.testing import learner_attr

MOD = "mygpt.model.attention"
FIXTURE = Path(__file__).parent / "fixtures" / "m07_hf_gpt2attention.pt"


def fn(name):
    return learner_attr(MOD, name, "M07")


def cfg(**kw):
    base = dict(n_embd=32, n_head=4, block_size=8, dropout=0.0, bias=True)
    base.update(kw)
    return SimpleNamespace(**base)


def _forbid_sdpa(monkeypatch):
    def boom(*a, **k):
        raise AssertionError(
            "the manual path called F.scaled_dot_product_attention. Task 1 and the use_flash=False path "
            f"must compute the scores, mask, softmax and weighted sum yourself."
        )

    monkeypatch.setattr(F, "scaled_dot_product_attention", boom)


def _load_fixture():
    return torch.load(FIXTURE, weights_only=True)


def _module_from_fixture(fx, use_flash=False):
    CSA = fn("CausalSelfAttention")
    m = CSA(SimpleNamespace(**fx["config"]), use_flash=use_flash)
    sd = dict(m.named_parameters())
    with torch.no_grad():
        for name, t in fx["state_dict"].items():
            assert name in sd, (
                f"your module has no parameter named {name!r} (it has {sorted(sd)}). The names c_attn / c_proj "
                f"are fixed so Module 09 can load GPT-2's weights."
            )
            assert sd[name].shape == t.shape, (
                f"{name}: your shape {tuple(sd[name].shape)}, expected nn.Linear layout {tuple(t.shape)} "
                "(fan_out, fan_in)"
            )
            sd[name].copy_(t)
    return m.eval()


# --------------------------------------------------------------------------------------
class TestSingleHead:
    def test_hand_example(self, monkeypatch):
        _forbid_sdpa(monkeypatch)
        f = fn("causal_attention_single_head")
        q = torch.tensor([[[1.0, 0.0], [1.0, 1.0], [0.0, 2.0]]])  # (B, T, hs) = (1, 3, 2)
        k = torch.tensor([[[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]]])
        v = torch.tensor([[[1.0, 0.0], [0.0, 1.0], [2.0, 2.0]]])
        y = f(q, k, v)
        # scores = q @ k^T = [[1, 0, 1], [1, 1, 2], [0, 2, 2]], times 1/sqrt(2); mask keeps s <= t.
        # row 0: only key 0           -> weights [1, 0, 0]          -> y0 = v0 = [1, 0]
        # row 1: [1, 1]/sqrt2 equal   -> weights [0.5, 0.5, 0]      -> y1 = [0.5, 0.5]
        # row 2: [0, 2, 2]/sqrt2 = [0, 1.414214, 1.414214]; e = exp(1.414214) = 4.113250
        #        weights [1, e, e] / (1 + 2e) = [0.108383, 0.445808, 0.445808]
        #        y2 = 0.108383*[1,0] + 0.445808*[0,1] + 0.445808*[2,2] = [1.000000, 1.337425]
        expected = torch.tensor([[[1.0, 0.0], [0.5, 0.5], [1.0, 1.337425]]])
        assert y.shape == (1, 3, 2), f"expected shape (B, T, hs) = (1, 3, 2); observed {tuple(y.shape)}"
        assert torch.allclose(y, expected, atol=1e-5), (
            f"hand example: expected\n{expected}\nobserved\n{y}\n"
            "Known wrong answers: row 2 = [1.0, 1.4049] means the 1/sqrt(hs) scale is missing; row 0 not equal "
            "to [1, 0] or row 1 not [0.5, 0.5] means a position saw a LATER key (mask missing, built the wrong "
            "way round, or applied after softmax); row 0 = [0.4011, 0] means the mask was applied after softmax. "
            f""
        )

    def test_weights_are_causal_rows_summing_to_one(self, monkeypatch):
        _forbid_sdpa(monkeypatch)
        f = fn("causal_attention_single_head")
        T = 6
        g = torch.Generator().manual_seed(1)
        q = torch.randn(2, T, T, generator=g, dtype=torch.float64)
        k = torch.randn(2, T, T, generator=g, dtype=torch.float64)
        v = torch.eye(T, dtype=torch.float64).expand(2, T, T)  # with v = identity, y IS the weight matrix
        W = f(q, k, v)
        assert W.shape == (2, T, T), f"expected (2, {T}, {T}); observed {tuple(W.shape)}"
        above = torch.triu(W, diagonal=1)
        assert torch.equal(above, torch.zeros_like(above)), (
            "with v = identity the output is the attention-weight matrix. Entries ABOVE the diagonal (a query "
            f"looking at a later key) must be exactly 0; observed max {above.abs().max().item():.3e}. "
            f""
        )
        assert torch.allclose(W.sum(-1), torch.ones(2, T, dtype=torch.float64), atol=1e-12), (
            f"each row of weights must sum to 1 (softmax over the KEY dim, the last one); row sums:\n{W.sum(-1)}\n"
            f""
        )
        assert (W >= 0).all(), "attention weights must be non-negative"

    @pytest.mark.parametrize("shape", [(4, 16, 8), (2, 1, 4), (3, 64, 32), (1, 7, 64)])
    def test_matches_sdpa_oracle_float32(self, shape, monkeypatch):
        g = torch.Generator().manual_seed(sum(shape))
        q, k, v = (torch.randn(*shape, generator=g) for _ in range(3))
        expected = F.scaled_dot_product_attention(q, k, v, is_causal=True)  # oracle, computed before forbidding
        _forbid_sdpa(monkeypatch)
        y = fn("causal_attention_single_head")(q, k, v)
        assert y.shape == shape and y.dtype == torch.float32, (
            f"expected shape {shape} float32; observed {tuple(y.shape)} {y.dtype}"
        )
        d = (y - expected).abs().max().item()
        assert torch.allclose(y, expected, atol=1e-6, rtol=1e-5), (
            f"differs from F.scaled_dot_product_attention(q, k, v, is_causal=True) for shape {shape}: max abs diff "
            f"{d:.2e}. Check the scale uses hs = q.shape[-1] (here {shape[-1]})."
        )

    def test_matches_sdpa_oracle_float64_and_keeps_inputs(self, monkeypatch):
        g = torch.Generator().manual_seed(5)
        q, k, v = (torch.randn(2, 10, 4, generator=g, dtype=torch.float64) for _ in range(3))
        expected = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        copies = [t.clone() for t in (q, k, v)]
        _forbid_sdpa(monkeypatch)
        y = fn("causal_attention_single_head")(q, k, v)
        assert y.dtype == torch.float64, f"dtype must follow the input (float64); observed {y.dtype}"
        assert (y - expected).abs().max().item() < 1e-12, f"float64 result differs from the oracle."
        assert all(torch.equal(a, b) for a, b in zip((q, k, v), copies)), "q, k or v was modified in place"

    def test_T1_and_position0_equal_v(self, monkeypatch):
        _forbid_sdpa(monkeypatch)
        f = fn("causal_attention_single_head")
        q, k, v = torch.randn(3, 1, 5), torch.randn(3, 1, 5), torch.randn(3, 1, 5)
        assert torch.allclose(f(q, k, v), v, atol=1e-6), (
            f"with T = 1 the single key gets weight 1, so the output must equal v."
        )
        q, k, v = torch.randn(2, 6, 4), torch.randn(2, 6, 4), torch.randn(2, 6, 4)
        y = f(q, k, v)
        assert torch.allclose(y[:, 0], v[:, 0], atol=1e-6), (
            "the output at position 0 must equal v at position 0 (it may only look at itself). "
            f""
        )

    def test_causality(self, monkeypatch):
        _forbid_sdpa(monkeypatch)
        f = fn("causal_attention_single_head")
        g = torch.Generator().manual_seed(9)
        T, t = 8, 3
        q, k, v = (torch.randn(2, T, 4, generator=g, dtype=torch.float64) for _ in range(3))
        y = f(q, k, v)
        q2, k2, v2 = q.clone(), k.clone(), v.clone()
        for tens in (q2, k2, v2):
            tens[:, t + 1 :] += 10 * torch.randn(2, T - t - 1, 4, generator=g, dtype=torch.float64)
        y2 = f(q2, k2, v2)
        assert torch.allclose(y[:, : t + 1], y2[:, : t + 1], atol=1e-10), (
            f"changing q, k, v at positions > {t} changed the output at positions <= {t}: information flows "
            f"backwards in time."
        )
        assert not torch.allclose(y[:, t + 1 :], y2[:, t + 1 :]), "later outputs should change when later inputs change"


# --------------------------------------------------------------------------------------
class TestCausalSelfAttention:
    def test_structure_and_attributes(self):
        CSA = fn("CausalSelfAttention")
        m = CSA(cfg(dropout=0.1))
        assert isinstance(m, nn.Module), "CausalSelfAttention must subclass nn.Module"
        for name, (fi, fo) in {"c_attn": (32, 96), "c_proj": (32, 32)}.items():
            lin = getattr(m, name, None)
            assert isinstance(lin, nn.Linear), f"self.{name} must be an nn.Linear; observed {type(lin).__name__}"
            assert (lin.in_features, lin.out_features) == (fi, fo), (
                f"self.{name} must map {fi} -> {fo} features; observed {lin.in_features} -> {lin.out_features}. "
                f""
            )
            assert lin.bias is not None, f"self.{name} must have a bias when config.bias is True"
        for name in ("attn_dropout", "resid_dropout"):
            d = getattr(m, name, None)
            assert isinstance(d, nn.Dropout) and d.p == 0.1, (
                f"self.{name} must be nn.Dropout(config.dropout) = nn.Dropout(0.1); observed {d}"
            )
        assert m.n_head == 4 and m.n_embd == 32, f"n_head / n_embd attributes: observed {m.n_head}, {m.n_embd}"
        assert m.use_flash is False, "use_flash must default to False (the manual path)"
        nb = CSA(cfg(bias=False))
        assert nb.c_attn.bias is None and nb.c_proj.bias is None, "config.bias=False must give Linear layers without bias"

    def test_asserts_divisibility(self):
        CSA = fn("CausalSelfAttention")
        with pytest.raises(AssertionError):
            CSA(cfg(n_embd=30, n_head=4))

    def test_mask_buffer_not_in_state_dict(self):
        CSA = fn("CausalSelfAttention")
        m = CSA(cfg())
        mask = getattr(m, "mask", None)
        assert isinstance(mask, torch.Tensor), f"self.mask must be a tensor buffer; observed {type(mask).__name__}"
        assert tuple(mask.shape) == (8, 8), f"mask must be (block_size, block_size) = (8, 8); observed {tuple(mask.shape)}"
        assert torch.equal(mask.bool(), torch.tril(torch.ones(8, 8, dtype=torch.bool))), (
            f"mask must be lower-triangular (1/True on and below the diagonal):\n{mask}\n"
        )
        assert "mask" in dict(m.named_buffers()), "mask must be registered with register_buffer"
        assert all(p is not mask for p in m.parameters()), "mask must not be a parameter"
        keys = sorted(m.state_dict())
        assert keys == ["c_attn.bias", "c_attn.weight", "c_proj.bias", "c_proj.weight"], (
            f"state_dict keys must be exactly the 4 projection tensors; observed {keys}. The mask is rebuilt from "
            f"block_size, so register it with persistent=False."
        )
        assert sorted(CSA(cfg(bias=False)).state_dict()) == ["c_attn.weight", "c_proj.weight"]

    def test_parameter_count_gpt2_small(self):
        CSA = fn("CausalSelfAttention")
        m = CSA(SimpleNamespace(n_embd=768, n_head=12, block_size=1024, dropout=0.0, bias=True))
        n = sum(p.numel() for p in m.parameters())
        # c_attn 768*2304 + 2304 = 1,771,776 ; c_proj 768*768 + 768 = 590,592 ; total 2,362,368
        assert n == 2_362_368, f"expected 2,362,368 parameters for C=768; observed {n:,}."

    @pytest.mark.parametrize("T", [1, 2, 5, 8])
    def test_forward_shapes(self, T, monkeypatch):
        _forbid_sdpa(monkeypatch)
        m = fn("CausalSelfAttention")(cfg())
        y = m(torch.randn(3, T, 32))
        assert y.shape == (3, T, 32), (
            f"expected (B, T, C) = (3, {T}, 32); observed {tuple(y.shape)}. Use the shape checklist in notebook §5 "
            f"and print shapes after each step."
        )

    def test_matches_hf_gpt2attention(self, monkeypatch):
        _forbid_sdpa(monkeypatch)
        fx = _load_fixture()
        m = _module_from_fixture(fx)
        with torch.no_grad():
            y = m(fx["x"])
        d = (y - fx["y"]).abs().max().item()
        assert torch.allclose(y, fx["y"], atol=1e-5), (
            f"output differs from Hugging Face GPT2Attention with the same weights: max abs diff {d:.3e} "
            "(tolerance 1e-5). Usual causes: q, k, v split in the wrong order; heads merged without undoing the "
            f"transpose; mask/scale problems (Task 1 tests would show those)."
        )

    def test_n_head_1_equals_single_head(self, monkeypatch):
        _forbid_sdpa(monkeypatch)
        CSA, f = fn("CausalSelfAttention"), fn("causal_attention_single_head")
        m = CSA(cfg(n_embd=16, n_head=1)).double().eval()
        x = torch.randn(2, 7, 16, dtype=torch.float64)
        with torch.no_grad():
            q, k, v = m.c_attn(x).split(16, dim=2)  # GPT-2 layout: q, k, v along the last dim
            expected = m.c_proj(f(q, k, v))
            y = m(x)
        assert (y - expected).abs().max().item() < 1e-10, (
            "with n_head = 1 the module must equal c_proj(single_head(q, k, v)) where q, k, v are the three "
            f"consecutive C-slices of c_attn(x)."
        )

    def test_causality(self, monkeypatch):
        _forbid_sdpa(monkeypatch)
        m = fn("CausalSelfAttention")(cfg()).double().eval()
        x = torch.randn(2, 8, 32, dtype=torch.float64)
        for t in (0, 3, 6):
            x2 = x.clone()
            x2[:, t + 1 :] = torch.randn(2, 8 - t - 1, 32, dtype=torch.float64)
            with torch.no_grad():
                y, y2 = m(x), m(x2)
            assert torch.allclose(y[:, : t + 1], y2[:, : t + 1], atol=1e-10), (
                f"perturbing x at positions > {t} changed outputs at positions <= {t}. Each position may only "
                f"use itself and earlier positions."
            )

    def test_deterministic_in_train_mode_with_dropout_zero(self):
        m = fn("CausalSelfAttention")(cfg()).train()
        x = torch.randn(2, 5, 32)
        assert torch.equal(m(x), m(x)), "with dropout = 0.0 two forward passes in train mode must be identical"

    def test_dropout_only_in_train_mode(self, monkeypatch):
        _forbid_sdpa(monkeypatch)
        CSA = fn("CausalSelfAttention")
        m = CSA(cfg(dropout=0.5))
        ref = CSA(cfg(dropout=0.0))
        ref.load_state_dict(m.state_dict())
        x = torch.randn(2, 6, 32)
        m.train()
        assert not torch.equal(m(x), m(x)), "with dropout 0.5 in train mode two passes should differ"
        m.eval(); ref.eval()
        with torch.no_grad():
            assert torch.allclose(m(x), ref(x), atol=1e-6), (
                "in eval mode dropout must be off: a dropout-0.5 module must equal the same weights with dropout 0. "
                f"Use the nn.Dropout attributes (they follow train()/eval())."
            )

    def test_resid_dropout_applied_in_train_only(self, monkeypatch):
        _forbid_sdpa(monkeypatch)
        m = fn("CausalSelfAttention")(cfg(dropout=0.5))
        m.attn_dropout.p = 0.0  # isolate the output dropout
        m.resid_dropout.p = 0.5
        x = torch.randn(2, 6, 32)
        m.train()
        assert not torch.equal(m(x), m(x)), (
            "with attn_dropout.p = 0 and resid_dropout.p = 0.5 in train mode, two forward passes on the same input "
            "were identical, so self.resid_dropout is never applied. GPT-2 drops the output of c_proj. "
            f""
        )
        m.eval()
        with torch.no_grad():
            assert torch.equal(m(x), m(x)), (
                f"in eval mode resid_dropout must be off: two passes must be identical."
            )

    def test_gradients_reach_all_parameters(self):
        m = fn("CausalSelfAttention")(cfg())
        m(torch.randn(2, 5, 32)).pow(2).mean().backward()
        for name, p in m.named_parameters():
            assert p.grad is not None and torch.isfinite(p.grad).all() and p.grad.abs().sum() > 0, (
                f"{name} received no (or a non-finite) gradient"
            )

    def test_source_rules(self):
        fn("CausalSelfAttention")  # must exist first
        src = inspect.getsource(importlib.import_module(MOD))
        names = [
            tok.string
            for tok in tokenize.generate_tokens(io.StringIO(src).readline)
            if tok.type == tokenize.NAME  # code only: comments and strings (the docstring) are skipped
        ]
        banned = {"MultiheadAttention", "TransformerEncoderLayer", "TransformerDecoderLayer", "Transformer"}
        used = sorted(banned & set(names))
        assert not used, f"mygpt/model/attention.py uses ready-made attention: {used}. Build it yourself."
        n = names.count("scaled_dot_product_attention")
        assert n <= 1, (
            f"scaled_dot_product_attention appears {n} times in your code; it belongs only in the use_flash "
            "branch (one call site). The single-head function and the manual path are yours."
        )


# --------------------------------------------------------------------------------------
class TestFlashTransition:
    def test_flag_constructor_and_runtime(self):
        CSA = fn("CausalSelfAttention")
        assert CSA(cfg(), use_flash=True).use_flash is True, "CausalSelfAttention(config, use_flash=True) must set self.use_flash"

    def test_flash_path_calls_sdpa(self, monkeypatch):
        m = fn("CausalSelfAttention")(cfg(dropout=0.1), use_flash=True).train()
        calls = []
        real = F.scaled_dot_product_attention

        def spy(*a, **k):
            # dropout_p is the 5th parameter of SDPA (query, key, value, attn_mask, dropout_p, ...)
            calls.append(dict(k, dropout_p=k.get("dropout_p", a[4] if len(a) > 4 else 0.0)))
            return real(*a, **k)

        monkeypatch.setattr(F, "scaled_dot_product_attention", spy)
        x = torch.randn(2, 5, 32)
        m(x)
        assert calls, (
            "with use_flash=True the forward pass never called F.scaled_dot_product_attention (call it as "
            f"F.scaled_dot_product_attention so it is found at call time)."
        )
        assert calls[0].get("is_causal") is True, f"pass is_causal=True as a keyword; observed kwargs {calls[0]}"
        assert calls[0]["dropout_p"] == 0.1, (
            f"in train mode with config.dropout = 0.1, dropout_p must be 0.1; observed {calls[0]['dropout_p']}. "
            f""
        )
        m.eval()
        with torch.no_grad():
            m(x)
        assert calls[-1]["dropout_p"] == 0.0, (
            f"in eval mode dropout_p must be 0.0 (SDPA does not know about eval()); observed {calls[-1]['dropout_p']}. "
            f""
        )

    @pytest.mark.parametrize("mode", ["train", "eval"])
    @pytest.mark.parametrize("C,nh,T", [(32, 4, 8), (48, 6, 5), (16, 1, 3), (64, 8, 1)])
    def test_flash_agrees_with_manual(self, C, nh, T, mode):
        m = fn("CausalSelfAttention")(cfg(n_embd=C, n_head=nh))
        getattr(m, mode)()
        x = torch.randn(2, T, C)
        m.use_flash = False
        y_manual = m(x)
        m.use_flash = True
        y_flash = m(x)
        d = (y_manual - y_flash).abs().max().item()
        assert torch.allclose(y_manual, y_flash, atol=1e-5), (
            f"use_flash=True and use_flash=False disagree (C={C}, nh={nh}, T={T}, {mode} mode): max abs diff {d:.2e}. "
            f"Everything except the attention core must be shared."
        )

    def test_flash_matches_hf_gpt2attention(self):
        fx = _load_fixture()
        m = _module_from_fixture(fx, use_flash=True)
        with torch.no_grad():
            y = m(fx["x"])
        assert torch.allclose(y, fx["y"], atol=1e-5), (
            f"flash path differs from HF GPT2Attention: max abs diff {(y - fx['y']).abs().max().item():.3e}"
        )

    def test_flash_respects_eval_mode_dropout(self):
        CSA = fn("CausalSelfAttention")
        m = CSA(cfg(dropout=0.5), use_flash=True).eval()
        x = torch.randn(2, 6, 32)
        with torch.no_grad():
            y_flash = m(x)
            m.use_flash = False
            y_manual = m(x)
        assert torch.allclose(y_flash, y_manual, atol=1e-5), (
            "with dropout 0.5 in eval mode the flash path must not drop anything: dropout_p must be 0.0 when "
            f"not training."
        )

    def test_flash_uses_dropout_in_train_mode(self):
        m = fn("CausalSelfAttention")(cfg(dropout=0.5), use_flash=True).train()
        m.resid_dropout.p = 0.0  # isolate the attention-weight dropout
        x = torch.randn(2, 6, 32)
        assert not torch.equal(m(x), m(x)), (
            "with dropout 0.5 in train mode the flash path should drop attention weights (dropout_p = "
            f"self.attn_dropout.p while training)."
        )
