"""Module 08 tests for mygpt/model/layers.py.

Where the expected values come from (details in tests/fixtures/PROVENANCE.md):
1. Hand-checkable examples with the arithmetic in comments (LayerNorm of [1, 2, 3, 4],
   gelu at a few points, parameter counts).
2. PyTorch's own torch.nn.functional.layer_norm / nn.LayerNorm and
   F.gelu(approximate="tanh") as ORACLES (torch 2.14.0, CPU). Your code may not call them:
   the tests block them while your code runs, and a source scan checks the file.
3. Hugging Face transformers 5.19.0 GPT2MLP and GPT2Block (n_embd=32, n_head=4) run
   privately on a fixed input with random weights: tests/fixtures/m08_hf_gpt2block.pt.
   HF stores its linear weights as Conv1D (fan_in, fan_out); the fixture already holds them
   in nn.Linear layout (fan_out, fan_in), i.e. transposed.
4. Invariants: LayerNorm statistics per position, independence across positions and batch
   elements, shapes, residual identity when both sublayers are silenced, causality,
   parameter names and counts, gradients.

Configs are plain types.SimpleNamespace objects with the GPTConfig field names, so this
module does not depend on Module 09. Learner names are fetched inside each test, so a name
you have not written yet fails with "not written yet". Block needs your Module 07
CausalSelfAttention.
"""

import importlib
import inspect
import io
import re
import tokenize
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from mygpt_support.testing import learner_attr

MOD = "mygpt.model.layers"
ATT = "mygpt.model.attention"
FIXTURE = Path(__file__).parent / "fixtures" / "m08_hf_gpt2block.pt"

BLOCK_KEYS = {
    "ln_1.weight", "ln_1.bias", "attn.c_attn.weight", "attn.c_attn.bias", "attn.c_proj.weight",
    "attn.c_proj.bias", "ln_2.weight", "ln_2.bias", "mlp.c_fc.weight", "mlp.c_fc.bias",
    "mlp.c_proj.weight", "mlp.c_proj.bias",
}


def _require_m07():
    """Module 07's CausalSelfAttention must exist before layers.py can be imported or a Block built."""
    try:
        return learner_attr(ATT, "CausalSelfAttention", "M07")
    except (NotImplementedError, ImportError):
        raise NotImplementedError(
            "M08: Module 07 is a prerequisite. mygpt/model/layers.py imports CausalSelfAttention from "
            "mygpt/model/attention.py, which is missing or does not define it yet. Finish Module 07 first "
            "(uv run pytest modules/07_causal_attention -q)."
        ) from None


def fn(name):
    try:
        importlib.import_module(MOD)
    except ImportError:
        _require_m07()  # gives the prerequisite message if that is the cause
        raise
    return learner_attr(MOD, name, "M08")


def cfg(**kw):
    base = dict(n_embd=32, n_head=4, block_size=8, dropout=0.0, bias=True)
    base.update(kw)
    return SimpleNamespace(**base)


def _forbid_library(monkeypatch):
    """Block PyTorch's ready-made layer norm and GELU while the learner's code runs (oracles are computed first)."""

    def boom(what):
        def f(*a, **k):
            raise AssertionError(
                f"your code called {what}, which is a test ORACLE in this module. Write the computation with tensor "
                f"operations (notebook §8)."
            )

        return f

    monkeypatch.setattr(F, "layer_norm", boom("F.layer_norm (nn.LayerNorm uses it too)"))
    monkeypatch.setattr(torch, "layer_norm", boom("torch.layer_norm"))
    monkeypatch.setattr(F, "gelu", boom("F.gelu (nn.GELU uses it too)"))


def _load_fixture():
    return torch.load(FIXTURE, weights_only=True)


# ======================================================================================
class TestLayerNorm:
    def test_parameters(self):
        LN = fn("LayerNorm")
        ln = LN(6)
        assert isinstance(ln, nn.Module), "LayerNorm must subclass nn.Module (call super().__init__() first)"
        params = dict(ln.named_parameters())
        assert set(params) == {"weight", "bias"}, (
            f"LayerNorm(6) must register exactly the parameters 'weight' and 'bias'; observed {sorted(params)}. "
            f""
        )
        assert isinstance(ln.weight, nn.Parameter) and tuple(ln.weight.shape) == (6,), (
            f"weight must be an nn.Parameter of shape (6,); observed {type(ln.weight).__name__} "
            f"{tuple(getattr(ln.weight, 'shape', ()))}"
        )
        assert torch.equal(ln.weight.detach(), torch.ones(6)), "weight must start at ones (scale 1: no change)"
        assert torch.equal(ln.bias.detach(), torch.zeros(6)), "bias must start at zeros (shift 0: no change)"
        assert ln.weight.dtype == torch.float32, f"parameters should be float32; observed {ln.weight.dtype}"

    def test_bias_false(self):
        LN = fn("LayerNorm")
        ln = LN(6, bias=False)
        assert ln.bias is None, f"LayerNorm(6, bias=False) must store self.bias = None; observed {type(ln.bias)}"
        assert [n for n, _ in ln.named_parameters()] == ["weight"], (
            f"with bias=False only 'weight' may be registered; observed {[n for n, _ in ln.named_parameters()]}"
        )
        x = torch.randn(2, 3, 6)
        out = ln(x)
        assert out.shape == x.shape, f"bias=False forward: expected shape {tuple(x.shape)}, observed {tuple(out.shape)}"
        # with weight 1 and no bias the output is the plain normalized x
        assert torch.allclose(out, F.layer_norm(x, (6,)), atol=1e-6), (
            f"bias=False output differs from the normalized input."
        )

    def test_hand_example(self, monkeypatch):
        LN = fn("LayerNorm")
        _forbid_library(monkeypatch)
        out = LN(4)(torch.tensor([1.0, 2.0, 3.0, 4.0]))
        # mean = (1+2+3+4)/4 = 2.5; deviations [-1.5, -0.5, 0.5, 1.5]; squares [2.25, 0.25, 0.25, 2.25]
        # var (BIASED, divide by 4) = 5/4 = 1.25;  sqrt(1.25 + 1e-5) = 1.1180384
        # y = deviations / 1.1180384 = [-1.341635, -0.447212, 0.447212, 1.341635]; weight 1, bias 0
        expected = torch.tensor([-1.341635, -0.447212, 0.447212, 1.341635])
        assert out.shape == (4,), f"a 1-D input of 4 numbers must give 4 numbers; observed shape {tuple(out.shape)}"
        # atol 2e-6 with rtol 0: tight enough to separate eps inside vs outside the sqrt (they differ by 6e-6)
        assert torch.allclose(out, expected, atol=2e-6, rtol=0), (
            f"LayerNorm of [1, 2, 3, 4]: expected {expected.tolist()}, observed {[round(v, 6) for v in out.tolist()]}. "
            "Known wrong answers: [-1.161891, -0.387297, 0.387297, 1.161891] means the UNBIASED variance (divide by "
            "n - 1 = 3; torch's .var() and .std() do that by default); [-1.341629, -0.447210, ...] (differs by about "
            "6e-6, in the 6th digit) means eps was added OUTSIDE the square root (test_eps_is_used_inside_sqrt "
            "shows that bug more loudly). "
            f""
        )

    def test_constant_vector_gives_zeros(self, monkeypatch):
        LN = fn("LayerNorm")
        _forbid_library(monkeypatch)
        out = LN(4)(torch.tensor([[5.0, 5.0, 5.0, 5.0]]))
        # mean 5, every deviation 0, var 0: y = 0 / sqrt(0 + 1e-5) = 0, then * 1 + 0
        assert torch.isfinite(out).all(), (
            f"LayerNorm of a constant vector gave {out.tolist()}: a division by zero. eps belongs inside the square "
            f"root so the denominator is sqrt(0 + eps) > 0."
        )
        assert torch.equal(out, torch.zeros(1, 4)), f"expected exact zeros, observed {out.tolist()}"

    @pytest.mark.parametrize("shape", [(2, 5, 16), (3, 7), (1, 1, 32), (4, 2, 3, 8)])
    def test_matches_torch_layer_norm(self, shape, monkeypatch):
        LN = fn("LayerNorm")
        g = torch.Generator().manual_seed(sum(shape))
        C = shape[-1]
        x = 3.0 * torch.randn(*shape, generator=g) + 1.5
        w = 1.0 + 0.5 * torch.randn(C, generator=g)
        b = 0.5 * torch.randn(C, generator=g)
        expected = F.layer_norm(x, (C,), w, b, eps=1e-5)  # oracle, computed before blocking it
        ln = LN(C)
        with torch.no_grad():
            ln.weight.copy_(w)
            ln.bias.copy_(b)
        _forbid_library(monkeypatch)
        out = ln(x)
        assert out.shape == x.shape and out.dtype == x.dtype, (
            f"expected shape {tuple(x.shape)} {x.dtype}; observed {tuple(out.shape)} {out.dtype}"
        )
        d = (out - expected).abs().max().item()
        assert torch.allclose(out, expected, atol=1e-6, rtol=1e-6), (
            f"differs from F.layer_norm(x, ({C},), weight, bias, eps=1e-5) for shape {shape}: max abs diff {d:.2e}. "
            "Normalize over the LAST dim only, biased variance, eps inside the sqrt, then * weight + bias. "
            f""
        )

    def test_matches_nn_layernorm_float64_and_keeps_input(self, monkeypatch):
        LN = fn("LayerNorm")
        g = torch.Generator().manual_seed(3)
        x = torch.randn(2, 4, 10, generator=g, dtype=torch.float64)
        ref = nn.LayerNorm(10, eps=1e-5).double()
        ln = LN(10).double()
        with torch.no_grad():
            ref.weight.copy_(torch.randn(10, generator=g, dtype=torch.float64))
            ref.bias.copy_(torch.randn(10, generator=g, dtype=torch.float64))
            ln.weight.copy_(ref.weight)
            ln.bias.copy_(ref.bias)
            expected = ref(x)
        copy = x.clone()
        _forbid_library(monkeypatch)
        out = ln(x)
        assert out.dtype == torch.float64, f"dtype must follow the input (float64); observed {out.dtype}"
        assert (out - expected).abs().max().item() < 1e-12, (
            f"float64 result differs from nn.LayerNorm by {(out - expected).abs().max().item():.2e}. "
            f""
        )
        assert torch.equal(x, copy), "LayerNorm modified its input in place"

    def test_eps_is_used_inside_sqrt(self, monkeypatch):
        LN = fn("LayerNorm")
        g = torch.Generator().manual_seed(4)
        x = torch.randn(3, 5, 8, generator=g)
        exp_eps1 = F.layer_norm(x, (8,), eps=1.0)
        exp_huge = F.layer_norm(x, (8,), eps=1e6)
        _forbid_library(monkeypatch)
        out1 = LN(8, eps=1.0)(x)
        assert torch.allclose(out1, exp_eps1, atol=1e-6), (
            f"LayerNorm(8, eps=1.0) differs from F.layer_norm(x, (8,), eps=1.0) by "
            f"{(out1 - exp_eps1).abs().max().item():.2e}. Use the eps given to __init__ (not a hard-coded 1e-5), "
            f"inside the square root: sqrt(var + eps)."
        )
        huge = LN(8, eps=1e6)(x)
        assert huge.abs().max().item() < 1e-2 and torch.allclose(huge, exp_huge, atol=1e-7), (
            f"with eps = 1e6 the denominator is about sqrt(1e6) = 1000, so outputs must shrink to about "
            f"(x - mean) / 1000; observed max |out| = {huge.abs().max().item():.3g}."
        )

    def test_per_position_mean_zero_std_one(self, monkeypatch):
        LN = fn("LayerNorm")
        g = torch.Generator().manual_seed(5)
        x = torch.randn(4, 6, 64, generator=g) * torch.linspace(0.1, 10.0, 6).view(1, 6, 1) + 7.0
        _forbid_library(monkeypatch)
        out = LN(64)(x)
        mean = out.mean(-1)
        std = out.var(-1, unbiased=False).sqrt()
        assert torch.allclose(mean, torch.zeros(4, 6), atol=1e-5), (
            f"with weight 1 and bias 0, every position's output must have mean 0 over its 64 features; observed "
            f"means up to {mean.abs().max().item():.2e}. You may be averaging over the wrong dim (it is the last, "
            f"-1)."
        )
        assert torch.allclose(std, torch.ones(4, 6), atol=1e-3), (
            f"every position's output must have (biased) std 1 over its features; observed range "
            f"[{std.min().item():.4f}, {std.max().item():.4f}]."
        )

    def test_positions_and_batch_elements_are_independent(self, monkeypatch):
        LN = fn("LayerNorm")
        g = torch.Generator().manual_seed(6)
        x = torch.randn(3, 4, 16, generator=g)
        _forbid_library(monkeypatch)
        ln = LN(16)
        full = ln(x)
        alone = ln(x[1:2, 2:3])  # one position of one batch element, normalized on its own
        assert torch.allclose(full[1:2, 2:3], alone, atol=1e-6), (
            "the output at one position changed depending on what else was in the batch/sequence. LayerNorm uses "
            "only the features of that one position (unlike BatchNorm, which averages over the batch). "
            f""
        )
        x2 = x.clone()
        x2[0] += 100.0 * torch.randn(4, 16, generator=g)  # change batch element 0 drastically
        assert torch.allclose(ln(x2)[1:], full[1:], atol=1e-6), "changing batch element 0 changed the others"

    def test_train_eval_identical(self, monkeypatch):
        LN = fn("LayerNorm")
        x = torch.randn(2, 3, 8)
        _forbid_library(monkeypatch)
        ln = LN(8)
        a = ln.train()(x)
        b = ln.eval()(x)
        assert torch.equal(a, b), "LayerNorm must compute the same thing in train() and eval() mode (no running stats)"
        assert len(list(ln.buffers())) == 0, (
            f"LayerNorm should have no buffers (no running statistics); observed {[n for n, _ in ln.named_buffers()]}"
        )

    def test_gradients_match_nn_layernorm(self, monkeypatch):
        LN = fn("LayerNorm")
        g = torch.Generator().manual_seed(7)
        x = torch.randn(2, 5, 12, generator=g, dtype=torch.float64)
        up = torch.randn(2, 5, 12, generator=g, dtype=torch.float64)
        ref = nn.LayerNorm(12).double()
        with torch.no_grad():
            ref.weight.copy_(1 + torch.randn(12, generator=g, dtype=torch.float64))
            ref.bias.copy_(torch.randn(12, generator=g, dtype=torch.float64))
        xr = x.clone().requires_grad_(True)
        (ref(xr) * up).sum().backward()
        ln = LN(12).double()
        with torch.no_grad():
            ln.weight.copy_(ref.weight)
            ln.bias.copy_(ref.bias)
        xl = x.clone().requires_grad_(True)
        _forbid_library(monkeypatch)
        (ln(xl) * up).sum().backward()
        for name, mine, theirs in [("input", xl.grad, xr.grad), ("weight", ln.weight.grad, ref.weight.grad),
                                   ("bias", ln.bias.grad, ref.bias.grad)]:
            assert mine is not None, f"no gradient reached the {name}; was it detached or a plain tensor?"
            assert torch.allclose(mine, theirs, atol=1e-10), (
                f"gradient w.r.t. the {name} differs from nn.LayerNorm's (max diff "
                f"{(mine - theirs).abs().max().item():.2e})."
            )

    def test_source_rules(self):
        fn("LayerNorm")  # file must import and define it first
        src = inspect.getsource(importlib.import_module(MOD))
        # rebuild the CODE line by line from tokens: comments and strings (the docstring) are dropped
        lines: dict[int, list[str]] = {}
        for tok in tokenize.generate_tokens(io.StringIO(src).readline):
            if tok.type in (tokenize.NAME, tokenize.OP, tokenize.NUMBER):
                lines.setdefault(tok.start[0], []).append(tok.string)
        code = "\n".join(re.sub(r"\s*([.(])\s*", r"\1", " ".join(t)) for _, t in sorted(lines.items()))
        patterns = {
            r"\bnn\.LayerNorm\b": "nn.LayerNorm",
            r"\blayer_norm\(|\.layer_norm\b": "layer_norm",
            r"\bF\.gelu\b|functional\.gelu\b": "F.gelu / torch.nn.functional.gelu",
            r"\bnn\.GELU\b": "nn.GELU",
            r"\bTransformer(Encoder|Decoder)Layer\b": "nn.TransformerEncoderLayer / DecoderLayer",
            r"\bimport\b.*\b(LayerNorm|GELU|layer_norm|gelu)\b": "importing a library LayerNorm / GELU",
        }
        found = [label for pat, label in patterns.items() if re.search(pat, code)]
        assert not found, (
            f"mygpt/model/layers.py uses ready-made library pieces: {found}. In this module they are the tests' "
            "oracles; build LayerNorm and gelu from tensor operations."
        )


# ======================================================================================
class TestGelu:
    def test_hand_points(self, monkeypatch):
        gelu = fn("gelu")
        _forbid_library(monkeypatch)
        x = torch.tensor([0.0, 1.0, -1.0, -3.0, 3.0], dtype=torch.float64)
        out = gelu(x)
        # c = sqrt(2/pi) = 0.7978846
        # x = 1:  c * (1 + 0.044715) = 0.8335620; tanh = 0.6823840; 0.5 * 1 * 1.6823840 = 0.841192
        # x = -1: odd inner term -> tanh = -0.6823840; 0.5 * (-1) * 0.3176160 = -0.158808
        # x = -3: c * (-3 - 0.044715*27) = -3.3569437; tanh = -0.9975751; 0.5 * (-3) * 0.0024249 = -0.003637
        # x = 3:  3 - 0.003637 = 2.996363   (gelu(x) - gelu(-x) = x)
        expected = torch.tensor([0.0, 0.841192, -0.158808, -0.003637, 2.996363], dtype=torch.float64)
        assert out.shape == x.shape, f"gelu must keep the shape {tuple(x.shape)}; observed {tuple(out.shape)}"
        assert torch.allclose(out, expected, atol=1e-6), (
            f"gelu at [0, 1, -1, -3, 3]: expected {expected.tolist()}, observed {[round(v, 6) for v in out.tolist()]}. "
            "Known wrong answers: gelu(1) = 0.841345 and gelu(-3) = -0.004050 are the EXACT (erf) GELU, not GPT-2's "
            "tanh approximation; gelu(1) = 1 or gelu(-1) = 0 is ReLU. Check the constants sqrt(2/pi) and 0.044715 "
            f"and that the cube is x**3."
        )

    @pytest.mark.parametrize("dtype,tol", [(torch.float32, 1e-6), (torch.float64, 1e-12)])
    def test_matches_torch_gelu_tanh(self, dtype, tol, monkeypatch):
        gelu = fn("gelu")
        g = torch.Generator().manual_seed(11)
        x = (torch.rand(3, 7, 50, generator=g, dtype=torch.float64) * 16 - 8).to(dtype)  # inputs in [-8, 8)
        expected = F.gelu(x, approximate="tanh")  # oracle, computed before blocking it
        copy = x.clone()
        _forbid_library(monkeypatch)
        out = gelu(x)
        assert out.shape == x.shape and out.dtype == dtype, (
            f"expected shape {tuple(x.shape)} {dtype}; observed {tuple(out.shape)} {out.dtype}"
        )
        d = (out - expected).abs().max().item()
        assert d <= tol, (
            f"gelu differs from F.gelu(x, approximate='tanh') on inputs in [-8, 8) ({dtype}): max abs diff {d:.2e} "
            f"(tolerance {tol:.0e})."
        )
        assert torch.equal(x, copy), "gelu modified its input in place"

    def test_gradient_matches_torch(self, monkeypatch):
        gelu = fn("gelu")
        x = torch.linspace(-5, 5, 41, dtype=torch.float64)
        xr = x.clone().requires_grad_(True)
        F.gelu(xr, approximate="tanh").sum().backward()
        xl = x.clone().requires_grad_(True)
        _forbid_library(monkeypatch)
        gelu(xl).sum().backward()
        assert xl.grad is not None, "no gradient reached the input of gelu"
        assert torch.allclose(xl.grad, xr.grad, atol=1e-10), (
            f"d gelu / dx differs from the library's (max diff {(xl.grad - xr.grad).abs().max().item():.2e}). "
            f""
        )
        assert (xl.grad[x < 0] != 0).all(), "gelu's gradient should be nonzero for negative inputs (unlike ReLU)"


# ======================================================================================
class TestMLP:
    def test_structure_and_names(self):
        MLP = fn("MLP")
        m = MLP(cfg(dropout=0.1))
        assert isinstance(m, nn.Module), "MLP must subclass nn.Module"
        for name, (fi, fo) in {"c_fc": (32, 128), "c_proj": (128, 32)}.items():
            lin = getattr(m, name, None)
            assert isinstance(lin, nn.Linear), f"self.{name} must be an nn.Linear; observed {type(lin).__name__}"
            assert (lin.in_features, lin.out_features) == (fi, fo), (
                f"self.{name} must map {fi} -> {fo} features for C = 32 (the hidden layer is 4 * C = 128 wide); "
                f"observed {lin.in_features} -> {lin.out_features}."
            )
        assert isinstance(getattr(m, "dropout", None), nn.Dropout) and m.dropout.p == 0.1, (
            "self.dropout must be nn.Dropout(config.dropout) (p = 0.1 here)"
        )
        keys = set(dict(m.named_parameters()))
        assert keys == {"c_fc.weight", "c_fc.bias", "c_proj.weight", "c_proj.bias"}, (
            f"MLP parameter names must be exactly c_fc.weight, c_fc.bias, c_proj.weight, c_proj.bias (Module 09 "
            f"loads GPT-2's weights by these names); observed {sorted(keys)}"
        )
        nob = MLP(cfg(bias=False))
        assert set(dict(nob.named_parameters())) == {"c_fc.weight", "c_proj.weight"}, (
            "with config.bias = False both linear layers must have bias=False"
        )

    def test_parameter_count_gpt2_small(self):
        MLP = fn("MLP")
        n = sum(p.numel() for p in MLP(cfg(n_embd=768, n_head=12, block_size=16)).parameters())
        # c_fc 768*3072 + 3072 = 2,362,368; c_proj 3072*768 + 768 = 2,360,064
        assert n == 4_722_432, f"MLP parameter count for C = 768: expected 4,722,432, observed {n:,}."

    def test_matches_hf_gpt2mlp(self, monkeypatch):
        MLP = fn("MLP")
        fx = _load_fixture()
        m = MLP(SimpleNamespace(**fx["config"])).eval()
        own = dict(m.named_parameters())
        with torch.no_grad():
            for k, t in fx["block_state_dict"].items():
                if k.startswith("mlp."):
                    name = k[len("mlp."):]
                    assert name in own and own[name].shape == t.shape, (
                        f"MLP needs a parameter {name!r} of shape {tuple(t.shape)}; observed "
                        f"{ {n: tuple(p.shape) for n, p in own.items()} }"
                    )
                    own[name].copy_(t)
        _forbid_library(monkeypatch)
        with torch.no_grad():
            out = m(fx["x"])
        assert out.shape == fx["y_mlp"].shape, f"expected shape {tuple(fx['y_mlp'].shape)}, observed {tuple(out.shape)}"
        d = (out - fx["y_mlp"]).abs().max().item()
        assert d < 1e-5, (
            f"MLP output differs from Hugging Face GPT2MLP (same weights) by up to {d:.2e} (tolerance 1e-5). Order is "
            f"c_fc, gelu (tanh approximation), c_proj, dropout."
        )

    def test_positions_processed_independently(self, monkeypatch):
        MLP = fn("MLP")
        m = MLP(cfg()).eval()
        g = torch.Generator().manual_seed(12)
        x = torch.randn(2, 6, 32, generator=g)
        _forbid_library(monkeypatch)
        with torch.no_grad():
            full = m(x)
            one = m(x[:, 3])  # a (B, C) input: position 3 on its own
        assert torch.allclose(full[:, 3], one, atol=1e-6), (
            "the MLP output at position 3 depends on other positions (or the MLP rejects a (B, C) input); it must "
            f"act on the last dim only."
        )

    def test_dropout_only_in_train_mode(self, monkeypatch):
        MLP = fn("MLP")
        torch.manual_seed(0)
        m = MLP(cfg(dropout=0.5))
        x = torch.randn(2, 5, 32)
        _forbid_library(monkeypatch)
        with torch.no_grad():
            e1, e2 = m.eval()(x), m(x)
            t1 = m.train()(x)
        assert torch.equal(e1, e2), "in eval() mode the MLP must be deterministic (dropout off)"
        assert (t1 == 0).float().mean().item() > 0.3, (
            "in train() mode with dropout 0.5, about half the outputs should be zeroed by self.dropout"
        )


# ======================================================================================
def _block_cls():
    _require_m07()
    return fn("Block")


def _block_from_fixture(fx):
    Block = _block_cls()
    blk = Block(SimpleNamespace(**fx["config"])).eval()
    own = dict(blk.named_parameters())
    with torch.no_grad():
        for k, t in fx["block_state_dict"].items():
            assert k in own, (
                f"your Block has no parameter named {k!r} (it has {sorted(own)}). The names are fixed so Module 09 "
                f"can load GPT-2's weights."
            )
            assert own[k].shape == t.shape, f"{k}: your shape {tuple(own[k].shape)}, expected {tuple(t.shape)}"
            own[k].copy_(t)
    return blk


class TestBlock:
    def test_structure_and_names(self):
        Block = _block_cls()
        LN, MLP = fn("LayerNorm"), fn("MLP")
        CSA = learner_attr(ATT, "CausalSelfAttention", "M07")
        blk = Block(cfg())
        assert isinstance(blk, nn.Module), "Block must subclass nn.Module"
        for name, cls in [("ln_1", LN), ("attn", CSA), ("ln_2", LN), ("mlp", MLP)]:
            sub = getattr(blk, name, None)
            assert isinstance(sub, cls), (
                f"self.{name} must be an instance of your {cls.__name__} (from "
                f"{'mygpt/model/attention.py' if cls is CSA else 'this file'}); observed {type(sub).__name__}. "
                f""
            )
        keys = set(dict(blk.named_parameters()))
        assert keys == BLOCK_KEYS, (
            f"Block parameter names must be exactly the GPT-2 names (Module 09 loads weights by name).\n"
            f"missing: {sorted(BLOCK_KEYS - keys)}\nunexpected: {sorted(keys - BLOCK_KEYS)}\n"
        )

    def test_bias_false_has_no_biases(self):
        Block = _block_cls()
        keys = set(dict(Block(cfg(bias=False)).named_parameters()))
        expected = {k for k in BLOCK_KEYS if k.endswith(".weight")}
        assert keys == expected, (
            f"with config.bias = False the Block must have only the six weights; observed {sorted(keys)}. Pass "
            f"bias=config.bias to both LayerNorms (and the MLP's layers)."
        )

    def test_parameter_count_gpt2_small(self):
        Block = _block_cls()
        n = sum(p.numel() for p in Block(cfg(n_embd=768, n_head=12, block_size=16)).parameters())
        # ln_1 + ln_2: 2 * (768 + 768) = 3,072; attn: 2,362,368 (Module 07); mlp: 4,722,432 (Task 3)
        # total 3,072 + 2,362,368 + 4,722,432 = 7,087,872
        assert n == 7_087_872, f"Block parameter count for C = 768: expected 7,087,872, observed {n:,}."

    @pytest.mark.parametrize("T", [1, 5, 8])
    def test_output_shape_equals_input(self, T, monkeypatch):
        Block = _block_cls()
        blk = Block(cfg()).eval()
        _forbid_library(monkeypatch)
        out = blk(torch.randn(3, T, 32))
        assert out.shape == (3, T, 32), f"Block must map (B, T, C) = (3, {T}, 32) to the same shape; observed {tuple(out.shape)}"

    def test_residual_identity_when_sublayers_silenced(self, monkeypatch):
        Block = _block_cls()
        blk = Block(cfg()).eval()
        with torch.no_grad():
            for lin in (blk.attn.c_proj, blk.mlp.c_proj):
                lin.weight.zero_()
                lin.bias.zero_()
        x = torch.randn(2, 5, 32)
        _forbid_library(monkeypatch)
        with torch.no_grad():
            out = blk(x)
        assert torch.equal(out, x), (
            "with both c_proj layers zeroed, each sublayer adds exactly 0, so Block(x) must equal x EXACTLY; observed "
            f"max |Block(x) - x| = {(out - x).abs().max().item():.3e}. If it is not x, the running x itself is being "
            f"normalized (post-LN) or replaced instead of added to."
        )

    def test_sublayer_wiring_pre_ln(self, monkeypatch):
        Block = _block_cls()
        blk = Block(cfg()).eval()
        seen = {}
        hooks = [getattr(blk, n).register_forward_hook(
            lambda mod, inp, out, n=n: seen.__setitem__(n, (inp[0].detach().clone(), out.detach().clone())))
            for n in ("ln_1", "attn", "ln_2", "mlp")]
        x = torch.randn(2, 5, 32)
        _forbid_library(monkeypatch)
        with torch.no_grad():
            out = blk(x)
        for h in hooks:
            h.remove()
        missing = [n for n in ("ln_1", "attn", "ln_2", "mlp") if n not in seen]
        assert not missing, f"these submodules were never called in forward: {missing}."
        msg = f" (pre-LN order: x = x + attn(ln_1(x)); x = x + mlp(ln_2(x)))."
        assert torch.equal(seen["ln_1"][0], x), "ln_1 must receive the block's input x" + msg
        assert torch.equal(seen["attn"][0], seen["ln_1"][1]), "attn must receive ln_1's output" + msg
        mid = x + seen["attn"][1]
        assert torch.allclose(seen["ln_2"][0], mid, atol=1e-6), (
            "ln_2 must receive x + attn_output (the residual stream after the first addition)" + msg
        )
        assert torch.equal(seen["mlp"][0], seen["ln_2"][1]), "mlp must receive ln_2's output" + msg
        assert torch.allclose(out, mid + seen["mlp"][1], atol=1e-6), (
            "the block must return (x + attn_output) + mlp_output, not a normalized version of it" + msg
        )

    def test_matches_hf_gpt2block(self, monkeypatch):
        fx = _load_fixture()
        blk = _block_from_fixture(fx)
        _forbid_library(monkeypatch)
        with torch.no_grad():
            out = blk(fx["x"])
        assert out.shape == fx["y_block"].shape, f"expected shape {tuple(fx['y_block'].shape)}, observed {tuple(out.shape)}"
        d = (out - fx["y_block"]).abs().max().item()
        assert d < 1e-5, (
            f"Block output differs from Hugging Face GPT2Block (same weights, causal mask) by up to {d:.2e} "
            f"(tolerance 1e-5). Check test_sublayer_wiring_pre_ln and the LayerNorm/MLP tests first. "
            f""
        )

    def test_causality(self, monkeypatch):
        Block = _block_cls()
        torch.manual_seed(1)
        blk = Block(cfg()).double().eval()
        g = torch.Generator().manual_seed(13)
        x = torch.randn(2, 8, 32, generator=g, dtype=torch.float64)
        x2 = x.clone()
        x2[:, 4:] += 5 * torch.randn(2, 4, 32, generator=g, dtype=torch.float64)
        _forbid_library(monkeypatch)
        with torch.no_grad():
            y, y2 = blk(x), blk(x2)
        assert torch.allclose(y[:, :4], y2[:, :4], atol=1e-10), (
            "changing inputs at positions >= 4 changed the Block output at positions < 4. LayerNorm and the MLP "
            "work per position and attention is causal, so information must not flow backwards. See "
            f""
        )

    def test_residual_passes_gradient_unchanged(self, monkeypatch):
        Block = _block_cls()
        blk = Block(cfg())
        with torch.no_grad():
            for lin in (blk.attn.c_proj, blk.mlp.c_proj):
                lin.weight.zero_()
                lin.bias.zero_()
        x = torch.randn(2, 5, 32, requires_grad=True)
        up = torch.randn(2, 5, 32)
        _forbid_library(monkeypatch)
        (blk(x) * up).sum().backward()
        assert x.grad is not None and torch.allclose(x.grad, up, atol=1e-7), (
            "with both sublayers silenced, the only path from input to output is the residual '+', which passes the "
            "upstream gradient through unchanged (Module 01): x.grad should equal the upstream gradient. "
            f""
        )

    def test_gradients_reach_all_parameters(self, monkeypatch):
        Block = _block_cls()
        torch.manual_seed(2)
        blk = Block(cfg())
        _forbid_library(monkeypatch)
        blk(torch.randn(2, 5, 32)).pow(2).mean().backward()
        for name, p in blk.named_parameters():
            assert p.grad is not None and torch.isfinite(p.grad).all() and p.grad.abs().sum() > 0, (
                f"{name} received no (or a non-finite) gradient"
            )

    def test_dropout_config_eval_deterministic(self, monkeypatch):
        Block = _block_cls()
        blk = Block(cfg(dropout=0.2)).eval()
        assert blk.mlp.dropout.p == 0.2, "the MLP inside the Block must get config.dropout"
        x = torch.randn(2, 5, 32)
        _forbid_library(monkeypatch)
        with torch.no_grad():
            assert torch.equal(blk(x), blk(x)), "Block in eval() mode must be deterministic"
