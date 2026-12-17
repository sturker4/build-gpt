"""Module 09 tests for mygpt/model/gpt.py (GPTConfig, GPT, and the greedy generate function).

Where the expected values come from (details in tests/fixtures/PROVENANCE.md):
1. Hand arithmetic in comments: parameter counts (124,439,808 and 123,653,376), the
   initialization statistics (0.02 and 0.02 / sqrt(2 * n_layer)), ln(V) for the loss of
   an untrained model, the parameter-group counts.
2. mygpt_support/hf_keys.py: the 148 parameter names and stored shapes of Hugging Face's
   `gpt2` model.safetensors, read from the file's header.
3. Hugging Face transformers 5.19.0 GPT2LMHeadModel (`gpt2`, float32, CPU) run privately
   on 5 fixed prompts: tests/fixtures/m09_hf_gpt2.json (token ids, top-5 ids per
   position, greedy continuations, a reference loss) and m09_hf_gpt2_logits.npz
   (last-position logits on a fixed random subset of 8,192 vocabulary ids, plus the top
   50). Tolerance on logits: atol 2e-3, rtol 1e-3.
4. Invariants: shapes, tying, causality, gradients reaching every parameter, the context
   crop in generate, determinism.
5. Stand-ins with hand-computed answers: a weightless rule model (_RuleModel) whose next
   token depends on where its context starts and how long it is, so generate's crop is
   observable; fake state dicts (all-zero, built from hf_keys shapes, on the 'meta'
   device so nothing is allocated) fed to from_pretrained_gpt2 to check that it reads
   weights_path and raises AssertionError on a wrong name, shape or a missing tensor.

TestPretrained and the last TestGenerate test need OpenAI's weights (548 MB) in
~/.cache/mygpt/gpt2/. They never download: if the file is not cached they are SKIPPED
with a message. Download once with
    uv run pytest modules/09_gpt2_model -m network
(or the download cell in the notebook, notebook §2). Learner names are fetched inside each
test, so a name you have not written yet fails with "not written yet".
"""

from __future__ import annotations

import importlib
import inspect
import io
import json
import math
import re
import tokenize
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from mygpt_support.assets import GPT2_WEIGHTS_SHA256, _sha256, get_gpt2_weights, gpt2_weights_cached
from mygpt_support.hf_keys import CONV1D_SUFFIXES, HF_BUFFER_SHAPES, HF_PARAM_SHAPES
from mygpt_support.testing import learner_attr

MOD = "mygpt.model.gpt"
GEN = "mygpt.model.gpt"  # (changed 2026-12-01, learner request) Module 09's greedy generate lives in gpt.py;
#                          mygpt/generate.py is Module 17's file (its own generate, with sampling).
FIX = Path(__file__).parent / "fixtures"
GOLD = json.loads((FIX / "m09_hf_gpt2.json").read_text(encoding="utf-8"))
LOGITS = np.load(FIX / "m09_hf_gpt2_logits.npz")


# ── helpers ───────────────────────────────────────────────────────────────────────────


_PREREQ_DIRS = {"M07": "07_causal_attention", "M08": "08_gpt2_layers"}


def _require(module_path, name, tag, what):
    try:
        return learner_attr(module_path, name, tag)
    except NotImplementedError:
        raise NotImplementedError(
            f"M09: Module {tag[1:]} is a prerequisite. {what} Finish it first "
            f"(uv run pytest modules/{_PREREQ_DIRS[tag]} -q)."
        ) from None


def _prereqs():
    _require("mygpt.model.attention", "CausalSelfAttention", "M07",
             "mygpt/model/layers.py imports CausalSelfAttention, which is not defined yet.")
    importlib.import_module("mygpt.model.layers")
    for n in ("Block", "LayerNorm"):
        _require("mygpt.model.layers", n, "M08", f"mygpt/model/gpt.py imports {n} from mygpt/model/layers.py.")


def fn(name):
    try:
        importlib.import_module(MOD)
    except ImportError:
        _prereqs()  # gives the prerequisite message if that is the cause
        raise
    return learner_attr(MOD, name, "M09")


def gen():
    return learner_attr(GEN, "generate", "M09")


def cfg(**kw):
    """Tiny config for fast tests; any field can be overridden."""
    base = dict(block_size=8, vocab_size=64, n_layer=2, n_head=2, n_embd=32, dropout=0.0, bias=True)
    base.update(kw)
    return fn("GPTConfig")(**base)


INIT_CFG = dict(block_size=64, vocab_size=512, n_layer=4, n_head=4, n_embd=128, dropout=0.0, bias=True)


def tiny(**kw):
    torch.manual_seed(0)
    return fn("GPT")(cfg(**kw))


def gpt2_small_meta():
    """GPT-2 small built on the 'meta' device: shapes and names without allocating 500 MB."""
    GPT, GPTConfig = fn("GPT"), fn("GPTConfig")
    try:
        with torch.device("meta"):
            return GPT(GPTConfig())
    except Exception:  # code that needs real values at build time: build it for real (slower)
        return GPT(GPTConfig())


def _code_only(path: Path) -> str:
    """Source text with comments and strings removed (so the contract docstring cannot trip the scan)."""
    out = []
    for tok in tokenize.generate_tokens(io.StringIO(path.read_text(encoding="utf-8")).readline):
        if tok.type not in (tokenize.COMMENT, tokenize.STRING):
            out.append(tok.string)
    return " ".join(out)


_PRE: dict = {}


def pretrained():
    """The learner's GPT.from_pretrained_gpt2(), loaded once per session; skip if the weights are not cached."""
    if gpt2_weights_cached() is None:
        pytest.skip(
            "GPT-2 weights are not cached in ~/.cache/mygpt/gpt2/ (548 MB). Download once with "
            "`uv run pytest modules/09_gpt2_model -m network` or the download cell in notebook §2, then re-run."
        )
    if "error" in _PRE:
        pytest.fail(f"from_pretrained_gpt2() failed earlier: {_PRE['error']}. Fix TestPretrained "
                    "test_loads_and_copies_every_tensor first.", pytrace=False)
    if "model" not in _PRE:
        GPT = fn("GPT")
        try:
            model = GPT.from_pretrained_gpt2()
        except NotImplementedError:
            raise
        except BaseException as e:
            _PRE["error"] = f"{type(e).__name__}: {e}"
            raise
        model.eval()
        misaligned = [n for n, p in model.named_parameters() if p.data_ptr() % 4 != 0]
        if misaligned:
            _PRE["error"] = f"parameters still point into the file's buffer: {misaligned[:3]}"
            pytest.fail(
                f"after from_pretrained_gpt2(), {len(misaligned)} parameters (e.g. {misaligned[:3]}) live at a memory "
                "address that is not a multiple of 4 bytes: they are the file's own tensors, not copies. On Apple "
                "laptops some matrix routines can crash the whole Python process ('Bus error') on such memory (seen "
                "with Hugging Face's generate on an M1; not every routine does), so the remaining tests are not run. "
                "Copy each value INTO the existing parameter instead of replacing the "
                f"parameter.",
                pytrace=False,
            )
        _PRE["model"] = model
    return _PRE["model"]


# ======================================================================================
class TestConfigAndModules:
    def test_gptconfig_fields_and_defaults(self):
        import dataclasses

        GPTConfig = fn("GPTConfig")
        assert dataclasses.is_dataclass(GPTConfig), "GPTConfig must be a @dataclass (Module 03 §5)"
        fields = [(f.name, f.default) for f in dataclasses.fields(GPTConfig)]
        expected = [("block_size", 1024), ("vocab_size", 50257), ("n_layer", 12), ("n_head", 12),
                    ("n_embd", 768), ("dropout", 0.0), ("bias", True)]
        assert fields == expected, (
            f"GPTConfig fields (name, default) in order: expected {expected}, observed {fields}."
        )

    def test_module_structure(self):
        Block = learner_attr("mygpt.model.layers", "Block", "M08")
        LayerNorm = learner_attr("mygpt.model.layers", "LayerNorm", "M08")
        m = tiny(dropout=0.1)
        assert isinstance(m, nn.Module), "GPT must subclass nn.Module"
        assert isinstance(m.transformer, nn.ModuleDict), (
            f"model.transformer must be an nn.ModuleDict; observed {type(m.transformer).__name__}"
        )
        assert set(m.transformer.keys()) == {"wte", "wpe", "drop", "h", "ln_f"}, (
            f"model.transformer must hold exactly wte, wpe, drop, h, ln_f; observed {sorted(m.transformer.keys())}. "
            f"These names are how OpenAI's weights find their place."
        )
        t = m.transformer
        assert isinstance(t.wte, nn.Embedding) and tuple(t.wte.weight.shape) == (64, 32), (
            f"wte must be nn.Embedding(vocab_size=64, n_embd=32); observed {t.wte}"
        )
        assert isinstance(t.wpe, nn.Embedding) and tuple(t.wpe.weight.shape) == (8, 32), (
            f"wpe must be nn.Embedding(block_size=8, n_embd=32), one row per POSITION; observed {t.wpe}"
        )
        assert isinstance(t.drop, nn.Dropout) and t.drop.p == 0.1, f"drop must be nn.Dropout(config.dropout); observed {t.drop}"
        assert isinstance(t.h, nn.ModuleList) and len(t.h) == 2 and all(isinstance(b, Block) for b in t.h), (
            f"h must be an nn.ModuleList of n_layer=2 of your Module 08 Blocks; observed {type(t.h).__name__} "
            f"of {[type(b).__name__ for b in t.h] if hasattr(t.h, '__iter__') else '?'}"
        )
        assert t.h[0] is not t.h[1], "the Blocks must be separate objects (one Block(config) per layer), not one block repeated"
        assert isinstance(t.ln_f, LayerNorm) and tuple(t.ln_f.weight.shape) == (32,), (
            f"ln_f must be your Module 08 LayerNorm(n_embd); observed {type(t.ln_f).__name__}"
        )
        assert isinstance(m.lm_head, nn.Linear) and m.lm_head.bias is None and tuple(m.lm_head.weight.shape) == (64, 32), (
            f"lm_head must be nn.Linear(n_embd, vocab_size, bias=False), weight (64, 32); observed {m.lm_head}"
        )
        assert m.config.n_embd == 32, "keep the config as self.config (generate reads model.config.block_size)"

    def test_weight_tying(self):
        m = tiny()
        assert m.lm_head.weight is m.transformer.wte.weight, (
            "lm_head.weight must be THE SAME Parameter object as transformer.wte.weight (checked with `is`). "
            "Equal values are not enough: training must update one tensor. See notebook §4 'Weight tying' and "
            f""
        )
        assert m.lm_head.weight.data_ptr() == m.transformer.wte.weight.data_ptr()
        names = [n for n, _ in m.named_parameters()]
        assert "lm_head.weight" not in names and "transformer.wte.weight" in names, (
            f"a tied weight is listed once by named_parameters(), under its first name; observed {names[:4]}..."
        )
        assert {"lm_head.weight", "transformer.wte.weight"} <= set(m.state_dict()), "state_dict lists both names"

    def test_parameter_names_and_shapes_match_hf_checkpoint(self):
        m = gpt2_small_meta()
        ours = {n: tuple(p.shape) for n, p in m.named_parameters()}
        expected = {}
        for k, shape in HF_PARAM_SHAPES.items():  # stored layout; Conv1D weights are transposed in nn.Linear
            expected["transformer." + k] = tuple(reversed(shape)) if k.endswith(CONV1D_SUFFIXES) else shape
        missing = sorted(set(expected) - set(ours))
        extra = sorted(set(ours) - set(expected))
        assert not missing and not extra, (
            f"named_parameters() of GPT(GPTConfig()) must be exactly 'transformer.' + the 148 checkpoint names "
            f"(mygpt_support/hf_keys.py). Missing: {missing[:5]}{' ...' if len(missing) > 5 else ''}; "
            f"unexpected: {extra[:5]}{' ...' if len(extra) > 5 else ''}."
        )
        bad = [(n, ours[n], expected[n]) for n in expected if ours[n] != expected[n]]
        assert not bad, f"shape mismatches (name, yours, expected in nn.Linear layout): {bad[:5]}"
        assert not any(k.endswith("attn.bias") and "c_attn" not in k for k in m.state_dict()), (
            "the attention mask must not be in state_dict (Module 07: persistent=False)"
        )

    def test_param_count_gpt2_small(self):
        m = gpt2_small_meta()
        n_all = m.get_num_params(non_embedding=False)
        n_default = m.get_num_params()
        # wte 50257*768 = 38,597,376; wpe 1024*768 = 786,432; 12 blocks * 7,087,872 = 85,054,464; ln_f 1,536
        # total 38,597,376 + 786,432 + 85,054,464 + 1,536 = 124,439,808 (lm_head is tied: +0)
        assert n_all == 124_439_808, (
            f"get_num_params(non_embedding=False) for GPTConfig(): expected 124,439,808, observed {n_all:,}. "
            f"163,037,184 = 124,439,808 + 38,597,376 means lm_head is NOT tied (or counted twice)."
        )
        # nanoGPT convention: subtract wpe only (786,432), keep wte because it is also the output layer
        assert n_default == 123_653_376, (
            f"get_num_params() (non_embedding=True by default): expected 124,439,808 - 786,432 (wpe) = 123,653,376, "
            f"observed {n_default:,}. 85,842,432 means wte was subtracted too."
        )

    def test_bias_false(self):
        m = tiny(bias=False)
        biases = [n for n, _ in m.named_parameters() if n.endswith(".bias")]
        assert not biases, f"GPTConfig(bias=False) must remove every bias, including ln_f's; observed {biases[:4]}"

    def test_source_rules(self):
        fn("GPT")
        code = _code_only(Path(importlib.import_module(MOD).__file__))
        for pat, what in [(r"\btransformers\b", "the transformers library"),
                          (r"GPT2LMHeadModel", "GPT2LMHeadModel"),
                          (r"\bTransformer(Encoder|Decoder)?(Layer)?\b", "nn.Transformer* modules")]:
            assert not re.search(pat, code), (
                f"mygpt/model/gpt.py uses {what}. Build the model from your own Blocks; Hugging Face is the tests' "
                "oracle only (notebook §10)."
            )


# ======================================================================================
class TestForward:
    def test_logits_shape_and_no_targets(self):
        m = tiny().eval()
        idx = torch.randint(0, 64, (3, 5))
        out = m(idx)
        assert isinstance(out, tuple) and len(out) == 2, f"forward must return (logits, loss); observed {type(out)}"
        logits, loss = out
        assert tuple(logits.shape) == (3, 5, 64) and logits.dtype == torch.float32, (
            f"logits must be (B, T, V) = (3, 5, 64) float32; observed {tuple(logits.shape)} {logits.dtype}. "
            f"See notebook §4 shape walk."
        )
        assert loss is None, f"targets=None must give loss None; observed {loss!r}"

    def test_loss_is_mean_cross_entropy_of_the_logits(self):
        m = tiny().eval()
        g = torch.Generator().manual_seed(1)
        idx = torch.randint(0, 64, (2, 7), generator=g)
        targets = torch.randint(0, 64, (2, 7), generator=g)
        logits, loss = m(idx, targets)
        assert loss is not None and loss.dim() == 0, f"loss must be a 0-dim tensor; observed {loss!r}"
        expected = F.cross_entropy(logits.view(-1, 64), targets.view(-1))
        wrong_inputs = F.cross_entropy(logits.view(-1, 64), idx.view(-1))
        assert torch.allclose(loss, expected, atol=1e-6), (
            f"loss {loss.item():.6f} != mean cross-entropy of YOUR logits against targets {expected.item():.6f}"
            + (" (it equals the loss against idx: use targets)" if torch.allclose(loss, wrong_inputs, atol=1e-6) else "")
            + f". Flatten logits to (B*T, V) and targets to (B*T,); no shift inside forward."
        )

    def test_longer_than_block_size_asserts(self):
        m = tiny().eval()
        m(torch.zeros(1, 8, dtype=torch.long))  # T == block_size is allowed
        with pytest.raises(AssertionError):
            m(torch.zeros(1, 9, dtype=torch.long))

    def test_positions_are_added(self):
        m = tiny().eval()
        idx = torch.full((1, 6), 7, dtype=torch.long)  # the same token at every position
        logits, _ = m(idx)
        # without position embeddings, causal attention over identical tokens gives the same vector everywhere
        spread = (logits[0] - logits[0, :1]).abs().max().item()
        assert spread > 1e-4, (
            f"with the same token at all 6 positions, the logits are identical at every position (max diff "
            f"{spread:.1e}): the position embeddings wpe(0..T-1) are not reaching the model. See notebook §5 and "
            f""
        )
        with torch.no_grad():
            m.transformer.wpe.weight[2] += 1.0
        logits2, _ = m(idx)
        assert not torch.allclose(logits2[0, 2], logits[0, 2]), "changing wpe row 2 must change the logits at position 2"
        assert torch.allclose(logits2[0, :2], logits[0, :2], atol=1e-6), (
            "changing wpe row 2 changed positions 0-1: position t must use wpe row t (torch.arange(T))"
        )

    def test_final_layernorm_feeds_lm_head(self):
        m = tiny().eval()
        seen = {}
        h1 = m.transformer.ln_f.register_forward_hook(lambda mod, i, o: seen.__setitem__("ln_f", o.detach().clone()))
        h2 = m.lm_head.register_forward_hook(lambda mod, i, o: seen.__setitem__("head_in", i[0].detach().clone()))
        h3 = m.transformer.h[-1].register_forward_hook(lambda mod, i, o: seen.__setitem__("last", o.detach().clone()))
        try:
            m(torch.randint(0, 64, (2, 5)))
        finally:
            for h in (h1, h2, h3):
                h.remove()
        assert "ln_f" in seen, f"transformer.ln_f was never called in forward."
        assert "head_in" in seen, "lm_head was never called in forward"
        assert torch.equal(seen["head_in"], seen["ln_f"]), "lm_head must receive exactly ln_f's output"
        ln_f = m.transformer.ln_f
        mean = seen["last"].mean(-1, keepdim=True)
        var = seen["last"].var(-1, keepdim=True, unbiased=False)
        expected = (seen["last"] - mean) / torch.sqrt(var + 1e-5) * ln_f.weight + ln_f.bias
        assert torch.allclose(seen["ln_f"], expected, atol=1e-5), "ln_f must receive the output of the LAST Block"

    def test_dropout_layer_receives_the_embedding_sum(self):
        m = tiny().eval()
        idx = torch.randint(0, 64, (2, 5))
        seen = {}
        h1 = m.transformer.drop.register_forward_hook(
            lambda mod, i, o: seen.__setitem__("drop", (i[0].detach().clone(), o.detach().clone())))
        h2 = m.transformer.h[0].register_forward_pre_hook(lambda mod, i: seen.__setitem__("h0", i[0].detach().clone()))
        try:
            m(idx)
        finally:
            h1.remove()
            h2.remove()
        assert "drop" in seen, (
            "transformer.drop was never called in forward. With dropout 0.0 it changes nothing, but the contract applies "
            f"it to wte(idx) + wpe(positions) so that a config with dropout > 0 behaves like GPT-2."
        )
        with torch.no_grad():
            want = m.transformer.wte(idx) + m.transformer.wpe(torch.arange(5))
        assert torch.allclose(seen["drop"][0], want, atol=1e-6), "transformer.drop must receive wte(idx) + wpe(0..T-1)"
        assert torch.equal(seen["h0"], seen["drop"][1]), "the first Block must receive drop's output"

    def test_causal(self):
        m = tiny().eval().double()
        g = torch.Generator().manual_seed(2)
        idx = torch.randint(0, 64, (2, 8), generator=g)
        a, _ = m(idx)
        idx2 = idx.clone()
        idx2[:, 5:] = torch.randint(0, 64, (2, 3), generator=g)
        b, _ = m(idx2)
        assert torch.allclose(a[:, :5], b[:, :5], atol=1e-10), (
            f"changing tokens at positions >= 5 changed the logits at positions < 5: the output at t must depend only "
            f"on tokens 0..t."
        )

    def test_every_parameter_gets_a_gradient(self):
        m = tiny()
        g = torch.Generator().manual_seed(3)
        idx = torch.randint(0, 64, (2, 8), generator=g)
        _, loss = m(idx, torch.randint(0, 64, (2, 8), generator=g))
        loss.backward()
        dead = [n for n, p in m.named_parameters() if p.grad is None or p.grad.abs().sum().item() == 0]
        assert not dead, (
            f"these parameters got no gradient from the loss: {dead[:6]}. Every parameter (wte, wpe, all Blocks, "
            f"ln_f) must be on the path from idx to the loss."
        )

    def test_loss_at_init_is_about_ln_V(self):
        torch.manual_seed(0)
        m = fn("GPT")(fn("GPTConfig")(**INIT_CFG))
        g = torch.Generator().manual_seed(4)
        idx = torch.randint(0, 512, (4, 64), generator=g)
        with torch.no_grad():
            _, loss = m(idx, torch.randint(0, 512, (4, 64), generator=g))
        # small init -> logits near 0 -> softmax near uniform 1/512 -> loss near ln(512) = 6.2383
        assert abs(loss.item() - math.log(512)) < 0.1, (
            f"an untrained model should be about uniformly unsure: loss ~ ln(512) = 6.238; observed {loss.item():.3f}. "
            f"Much larger means the logits are too big at init (check the 0.02 init and that lm_head is tied to the "
            f"small wte)."
        )


# ======================================================================================
def _stats(m, pick):
    vals = torch.cat([p.detach().flatten() for n, p in m.named_parameters() if pick(n, p)])
    return vals.numel(), vals.mean().item(), vals.std().item()


class TestInit:
    def _model(self):
        torch.manual_seed(0)
        return fn("GPT")(fn("GPTConfig")(**INIT_CFG))

    def test_linear_weights_std_002(self):
        m = self._model()
        n, mean, std = _stats(m, lambda n, p: p.dim() == 2 and n.startswith("transformer.h.") and not n.endswith("c_proj.weight"))
        # c_attn 128x384 + c_fc 128x512, 4 layers: 4 * (49,152 + 65,536) = 458,752 values
        assert n == 458_752, f"expected 458,752 c_attn + c_fc weight values for INIT_CFG; observed {n:,}"
        assert 0.018 < std < 0.022 and abs(mean) < 0.002, (
            f"c_attn and c_fc weights must be Normal(0, 0.02): observed mean {mean:.4f}, std {std:.4f}. "
            f"PyTorch's default nn.Linear init gives about 0.05 (uniform, 1/sqrt(fan_in)) here."
        )

    def test_c_proj_weights_scaled(self):
        m = self._model()
        target = 0.02 / math.sqrt(2 * 4)  # = 0.0070711: the residual stream receives 2 * n_layer = 8 contributions
        for which in ("attn.c_proj.weight", "mlp.c_proj.weight"):
            n, mean, std = _stats(m, lambda n, p, w=which: n.endswith(w))
            assert abs(std - target) < 0.0004 and abs(mean) < 0.001, (
                f"{which} (all 4 layers, {n:,} values) must be Normal(0, 0.02 / sqrt(2 * n_layer)) = std {target:.5f}; "
                f"observed std {std:.5f}. Known wrong values: 0.02000 (not scaled), 0.01000 (sqrt(n_layer)), "
                f"0.00250 (divided by 2 * n_layer without the sqrt), ~0.05 (PyTorch default)."
            )

    def test_embeddings_std_002(self):
        m = self._model()
        for name in ("transformer.wte.weight", "transformer.wpe.weight"):
            n, mean, std = _stats(m, lambda n, p, w=name: n == w)
            assert 0.018 < std < 0.022 and abs(mean) < 0.002, (
                f"{name} must be Normal(0, 0.02); observed std {std:.4f} (nn.Embedding's default is 1.0). "
                f""
            )

    def test_biases_zero_and_layernorm_identity(self):
        m = self._model()
        bad = [n for n, p in m.named_parameters()
               if n.endswith(".bias") and ".ln_" not in n and "ln_f" not in n and p.abs().max().item() != 0]
        assert not bad, f"every Linear bias must start at exactly 0; nonzero: {bad[:4]}."
        for n, p in m.named_parameters():
            if ".ln_" in n or "ln_f" in n:
                want = 1.0 if n.endswith("weight") else 0.0
                assert torch.all(p == want), f"{n} must keep LayerNorm's init ({want}); observed values {p[:3].tolist()}"

    def test_init_weights_method(self):
        m = tiny()
        assert callable(getattr(m, "_init_weights", None)), "GPT needs a method _init_weights(self, module)"
        torch.manual_seed(1)
        lin, emb, ln = nn.Linear(256, 256), nn.Embedding(512, 64), nn.LayerNorm(8)
        with torch.no_grad():
            lin.bias.fill_(3.0)
            ln.weight.fill_(5.0)
        for mod in (lin, emb, ln):
            m._init_weights(mod)
        assert 0.018 < lin.weight.std().item() < 0.022 and torch.all(lin.bias == 0), (
            f"_init_weights(nn.Linear) must draw the weight from Normal(0, 0.02) and zero the bias; observed weight "
            f"std {lin.weight.std().item():.4f}, bias max {lin.bias.abs().max().item()}"
        )
        assert 0.018 < emb.weight.std().item() < 0.022, (
            f"_init_weights(nn.Embedding) must draw Normal(0, 0.02); observed std {emb.weight.std().item():.4f}"
        )
        assert torch.all(ln.weight == 5.0), "_init_weights must leave other module types untouched"


class _DownloadCalled(Exception):
    pass


def _fake_file(drop=(), extra=None):
    """A stand-in for load_file's result: every checkpoint name (hf_keys.py) with its stored shape, all zeros.

    torch.zeros(()).expand(shape) is a view of ONE number, so the 548 MB of values are never allocated.
    """
    d = {k: torch.zeros(()).expand(s) for k, s in HF_PARAM_SHAPES.items() if k not in drop}
    d.update({k: torch.zeros(()).expand(s) for k, s in HF_BUFFER_SHAPES.items()})
    d.update(extra or {})
    return d


def _load_fake(monkeypatch, fake, path):
    """Call GPT.from_pretrained_gpt2(path) with load_file replaced by `fake` and downloading forbidden.

    The model is built on the 'meta' device (shapes, no memory), so this takes milliseconds instead of seconds.
    """
    GPT = fn("GPT")
    import mygpt_support.assets as assets_mod
    import safetensors.torch as st_mod

    gpt_mod = importlib.import_module(MOD)
    seen = []

    def fake_load_file(p, *args, **kwargs):
        seen.append(p)
        return dict(fake)

    def no_download(*args, **kwargs):
        raise _DownloadCalled()

    for mod in (assets_mod, gpt_mod):
        monkeypatch.setattr(mod, "get_gpt2_weights", no_download, raising=False)
    for mod in (st_mod, gpt_mod):
        monkeypatch.setattr(mod, "load_file", fake_load_file, raising=False)
    with torch.device("meta"):
        model = GPT.from_pretrained_gpt2(path)
    return model, seen


# ======================================================================================
class TestPretrained:
    def test_loader_reads_weights_path(self, monkeypatch, tmp_path):
        path = tmp_path / "my_copy" / "model.safetensors"
        try:
            m, seen = _load_fake(monkeypatch, _fake_file(), path)
        except _DownloadCalled:
            pytest.fail(
                f"from_pretrained_gpt2({str(path)!r}) called get_gpt2_weights(): when weights_path is given, read THAT "
                f"file; download only when it is None.",
                pytrace=False,
            )
        except NotImplementedError:
            raise
        except Exception as e:
            pytest.fail(
                f"from_pretrained_gpt2 raised {type(e).__name__}: {e} on a complete stand-in file (every checkpoint name "
                f"with its stored shape, all zeros, model built on the 'meta' device).",
                pytrace=False,
            )
        assert [str(p) for p in seen] == [str(path)], (
            f"load_file must be called once with weights_path {str(path)!r}; observed calls with {[str(p) for p in seen]}"
        )
        assert isinstance(m, fn("GPT")), f"from_pretrained_gpt2 must return a GPT; observed {type(m).__name__}"
        assert m.lm_head.weight is m.transformer.wte.weight, "tying must survive loading (copy into the parameters)"
        assert m.config == fn("GPTConfig")(), f"the loaded model must use GPTConfig() (defaults); observed {m.config}"

    @pytest.mark.parametrize("case", ["unexpected name", "wrong shape", "missing tensor"])
    def test_loader_checks_names_shapes_and_completeness(self, monkeypatch, tmp_path, case):
        if case == "unexpected name":
            fake, culprit = _fake_file(extra={"h.0.mlp.c_gate.weight": torch.zeros(768)}), "c_gate"
            what = "a file with an extra entry h.0.mlp.c_gate.weight, which the model does not have"
        elif case == "wrong shape":
            # (1,) would broadcast silently into ln_f.weight (768,) if copied without a shape check
            fake, culprit = _fake_file(extra={"ln_f.weight": torch.zeros(1)}), "ln_f.weight"
            what = "a file whose ln_f.weight has shape (1,) instead of (768,)"
        else:
            fake, culprit = _fake_file(drop=("ln_f.bias",)), "ln_f.bias"
            what = "a file without ln_f.bias, so transformer.ln_f.bias is never filled"
        try:
            _load_fake(monkeypatch, fake, tmp_path / "model.safetensors")
        except AssertionError as e:
            assert culprit in str(e), (
                f"for {what}, the AssertionError should name the culprit ({culprit!r}); its message was {str(e)!r}. "
                f""
            )
            return
        except NotImplementedError:
            raise
        except _DownloadCalled:
            pytest.fail("from_pretrained_gpt2(path) called get_gpt2_weights(); use weights_path when it is given",
                        pytrace=False)
        except Exception as e:
            pytest.fail(
                f"for {what}, from_pretrained_gpt2 raised {type(e).__name__}: {e}. The contract asks for an "
                f"AssertionError naming the culprit: check names and shapes before copying, and check afterwards that "
                f"every parameter was filled.",
                pytrace=False,
            )
        pytest.fail(
            f"from_pretrained_gpt2 accepted {what} without complaint. The contract asks you to check names and shapes as "
            f"you copy and to confirm every parameter was filled (AssertionError naming the culprit).",
            pytrace=False,
        )

    def test_loads_and_copies_every_tensor(self):
        m = pretrained()
        from safetensors import safe_open

        assert m.lm_head.weight is m.transformer.wte.weight, (
            "after loading, lm_head.weight is no longer the same object as wte.weight: loading must copy values "
            f"into the existing parameters, not replace them."
        )
        assert m.config == fn("GPTConfig")(), (
            f"from_pretrained_gpt2 must build GPTConfig() with its defaults (GPT-2 small, dropout 0.0); observed "
            f"{m.config}. The tests call .eval(), which would hide a dropout > 0 here."
        )
        with safe_open(str(gpt2_weights_cached()), framework="pt") as f:
            for k in ("wte.weight", "wpe.weight", "h.0.ln_1.weight", "h.0.attn.c_attn.bias", "h.0.attn.c_attn.weight",
                      "h.5.attn.c_proj.weight", "h.11.mlp.c_fc.weight", "h.11.mlp.c_proj.weight", "ln_f.bias"):
                file_t = f.get_tensor(k)
                expected = file_t.t() if k.endswith(CONV1D_SUFFIXES) else file_t
                ours = dict(m.named_parameters())["transformer." + k]
                assert torch.equal(ours.detach(), expected), (
                    f"model parameter transformer.{k} differs from the file's {k}"
                    + (" transposed (Conv1D stores (fan_in, fan_out); decide by NAME: attn.c_proj is square, so "
                       "shapes cannot warn you)" if k.endswith(CONV1D_SUFFIXES) else "")
                    + f"."
                )

    def test_last_position_logits_match_hf(self):
        m = pretrained()
        subset = torch.from_numpy(LOGITS["subset_ids"].astype(np.int64))
        for i, ids in enumerate(GOLD["prompt_ids"]):
            with torch.no_grad():
                logits, _ = m(torch.tensor([ids]))
            last = logits[0, -1]
            exp = torch.from_numpy(LOGITS["last_logits_subset"][i])
            d = (last[subset] - exp).abs().max().item()
            assert torch.allclose(last[subset], exp, atol=2e-3, rtol=1e-3), (
                f"prompt {i} {GOLD['prompts'][i]!r}: last-position logits differ from Hugging Face's GPT-2 on 8,192 "
                f"checked vocabulary ids, max abs diff {d:.3g} (tolerance 2e-3 + 1e-3 * |logit|). Typical values are "
                f"about -100; a diff of tens means a missing transpose, ln_f, wpe or a wrong mapping."
            )
            top_ids = torch.from_numpy(LOGITS["last_top_ids"][i].astype(np.int64))
            assert torch.allclose(last[top_ids], torch.from_numpy(LOGITS["last_top_vals"][i]), atol=2e-3, rtol=1e-3), (
                f"prompt {i}: logits of HF's 50 most likely next tokens differ"
            )
            lse = torch.logsumexp(last, 0).item()
            assert abs(lse - GOLD["last_logsumexp"][i]) < 2e-3, (
                f"prompt {i}: logsumexp over all 50,257 logits {lse:.4f} vs HF {GOLD['last_logsumexp'][i]:.4f}"
            )

    def test_argmax_at_every_position_matches_hf(self):
        m = pretrained()
        for i, ids in enumerate(GOLD["prompt_ids"]):
            with torch.no_grad():
                logits, _ = m(torch.tensor([ids]))
            ours = logits[0].argmax(-1).tolist()
            hf = [t[0] for t in GOLD["top5_ids_per_position"][i]]
            assert ours == hf, (
                f"prompt {i} {GOLD['prompts'][i]!r}: predicted next token per position {ours} vs HF {hf}. "
                f""
            )

    def test_loss_matches_hf(self):
        m = pretrained()
        ids = GOLD["loss"]["ids"]  # 65 tokens: x = first 64, y = last 64 (shifted by one)
        x, y = torch.tensor([ids[:-1]]), torch.tensor([ids[1:]])
        with torch.no_grad():
            _, loss = m(x, y)
        hf = GOLD["loss"]["hf_loss"]
        assert abs(loss.item() - hf) < 1e-3, (
            f"loss on the fixed 64-token text: HF GPT-2 gives {hf:.6f}, yours {loss.item():.6f}. "
            f"About {GOLD['loss']['wrong_loss_against_inputs']:.2f} means the loss was computed against the inputs "
            f"instead of the targets."
        )


# ======================================================================================
class TestOptimizer:
    def _opt(self, m, device_type="cpu"):
        return m.configure_optimizers(weight_decay=0.1, learning_rate=6e-4, betas=(0.9, 0.95), device_type=device_type)

    def test_two_groups_split_by_dimension(self):
        torch.manual_seed(0)
        m = fn("GPT")(fn("GPTConfig")(**INIT_CFG))
        opt = self._opt(m)
        assert isinstance(opt, torch.optim.AdamW), f"must return torch.optim.AdamW; observed {type(opt).__name__}"
        assert len(opt.param_groups) == 2, f"expected exactly 2 parameter groups; observed {len(opt.param_groups)}"
        by_wd = {g["weight_decay"]: g["params"] for g in opt.param_groups}
        assert set(by_wd) == {0.1, 0.0}, f"group weight decays must be 0.1 and 0.0; observed {list(by_wd)}"
        names = {id(p): n for n, p in m.named_parameters()}
        decayed = sorted(names.get(id(p), "?") for p in by_wd[0.1])
        plain = sorted(names.get(id(p), "?") for p in by_wd[0.0])
        # decayed (2-D): wte, wpe + per layer c_attn.w, attn.c_proj.w, c_fc.w, mlp.c_proj.w -> 2 + 4*4 = 18
        # not decayed (1-D): per layer ln_1 w/b, c_attn.b, attn.c_proj.b, ln_2 w/b, c_fc.b, mlp.c_proj.b = 8*4, + ln_f w/b = 34
        assert len(decayed) == 18 and all(dict(m.named_parameters())[n].dim() == 2 for n in decayed), (
            f"the weight-decay group must hold exactly the 18 two-dimensional tensors; observed {len(decayed)}: "
            f"{decayed[:5]}..."
        )
        assert len(plain) == 34 and all(dict(m.named_parameters())[n].dim() == 1 for n in plain), (
            f"the no-decay group must hold exactly the 34 one-dimensional tensors (biases, LayerNorm weights); "
            f"observed {len(plain)}."
        )
        all_ids = [id(p) for g in opt.param_groups for p in g["params"]]
        assert len(all_ids) == len(set(all_ids)) == len(names), (
            "every parameter must appear exactly once across the groups (the tied wte/lm_head weight once)"
        )

    def test_hyperparameters_and_fused_flag(self):
        m = tiny()
        opt = self._opt(m, "cpu")
        g = opt.param_groups[0]
        assert g["lr"] == 6e-4 and tuple(g["betas"]) == (0.9, 0.95), (
            f"lr and betas must be passed through; observed lr {g['lr']}, betas {g['betas']}"
        )
        assert g["eps"] == 1e-8, f"keep AdamW's default eps 1e-8; observed {g['eps']}"
        assert not opt.defaults.get("fused"), f"device_type 'cpu' must not request the fused kernel."
        opt_cuda = self._opt(m, "cuda")  # building it does not need a GPU; it only records the flag
        assert opt_cuda.defaults.get("fused") is True, (
            f"device_type 'cuda' must pass fused=True (AdamW has a 'fused' argument in this PyTorch)."
        )

    def test_one_step_updates_parameters(self):
        m = tiny()
        opt = self._opt(m)
        before = m.transformer.wpe.weight.detach().clone()
        _, loss = m(torch.randint(0, 64, (2, 8)), torch.randint(0, 64, (2, 8)))
        loss.backward()
        opt.step()
        assert not torch.equal(before, m.transformer.wpe.weight.detach()), "one optimizer step must change wpe"


class _RuleModel(nn.Module):
    """A stand-in for a GPT (generate's contract accepts anything with the same interface). No weights.

    Its "prediction" at position t of a context ctx is the token (ctx[0] + ctx[t] + t + 1) % 10, as a one-hot
    logits row. At the last position that is (first token + last token + context length) % 10, so the answer
    changes if the context starts at the wrong place or has the wrong length. It refuses contexts longer than
    block_size, like a real GPT, and records the grad mode and train/eval mode of every call.
    """

    def __init__(self, block_size=4):
        super().__init__()
        self.config = type("Cfg", (), {"block_size": block_size, "vocab_size": 10})()
        self.calls = []

    def forward(self, idx, targets=None):
        B, T = idx.shape
        assert T <= self.config.block_size, f"context of {T} tokens > block_size {self.config.block_size}"
        self.calls.append({"T": T, "grad_enabled": torch.is_grad_enabled(), "training": self.training})
        peak = (idx[:, :1] + idx + torch.arange(T) + 1) % 10
        return F.one_hot(peak, 10).float(), None


# ======================================================================================
class TestGenerate:
    def test_crops_to_the_last_block_size_tokens(self):
        generate = gen()
        m = _RuleModel(block_size=4).eval()
        prompt = torch.tensor([[3, 1, 4, 1, 5, 9], [2, 7, 1, 8, 2, 8]])  # 6 tokens > block_size 4
        # Row 0 by hand, rule (first + last + length) % 10 on the last 4 tokens:
        #   [4 1 5 9] -> 4+9+4 = 17 -> 7;  [1 5 9 7] -> 1+7+4 = 12 -> 2;  [5 9 7 2] -> 5+2+4 = 11 -> 1;  [9 7 2 1] -> 14 -> 4
        # Row 1: [1 8 2 8] -> 13 -> 3;  [8 2 8 3] -> 15 -> 5;  [2 8 3 5] -> 11 -> 1;  [8 3 5 1] -> 13 -> 3
        expected = [[7, 2, 1, 4], [3, 5, 1, 3]]
        # Known wrong crops: the FIRST 4 tokens every step gives [[8, 8, 8, 8], [4, 4, 4, 4]]; the last 3 tokens
        # gives [[3, 1, 3, 9], [9, 4, 5, 7]]; logits at position 0 instead of the last gives [[9, 3, 1, 9], [3, 7, 5, 7]].
        try:
            out = generate(m, prompt, 4)
        except AssertionError as e:
            pytest.fail(
                f"generate fed the model more than block_size=4 tokens ({e}): crop the running sequence to its LAST "
                f"block_size tokens before each call.",
                pytrace=False,
            )
        new = out[:, 6:].tolist()
        assert new == expected, (
            f"generated {new}, expected {expected} from a stand-in model whose next token is (first + last + length) "
            f"% 10 of its context (hand arithmetic in the test). [[8, 8, 8, 8], [4, 4, 4, 4]] means you kept the FIRST "
            f"block_size tokens; [[3, 1, 3, 9], [9, 4, 5, 7]] means one token too few; [[9, 3, 1, 9], [3, 7, 5, 7]] "
            f"means logits at position 0. Context lengths fed: {[c['T'] for c in m.calls]}."
        )
        m2 = _RuleModel(block_size=4).eval()
        # short prompt: [3 1] -> 3+1+2 = 6; [3 1 6] -> 12 -> 2; [3 1 6 2] -> 9; crop [1 6 2 9] -> 14 -> 4
        out2 = generate(m2, torch.tensor([[3, 1]]), 4)
        assert out2[0, 2:].tolist() == [6, 2, 9, 4], (
            f"prompt [3, 1], block_size 4: expected [6, 2, 9, 4] (no crop while the sequence fits, then the last 4); "
            f"observed {out2[0, 2:].tolist()}, context lengths fed {[c['T'] for c in m2.calls]}"
        )

    def test_shape_prefix_and_dtype(self):
        generate = gen()
        m = tiny().eval()
        idx = torch.randint(0, 64, (2, 3))
        copy = idx.clone()
        out = generate(m, idx, 4)
        assert torch.is_tensor(out) and tuple(out.shape) == (2, 7) and out.dtype == torch.long, (
            f"generate(model, (2, 3) prompt, 4) must return a (2, 7) int64 tensor; observed "
            f"{tuple(out.shape) if torch.is_tensor(out) else type(out)} {getattr(out, 'dtype', '')}"
        )
        assert torch.equal(out[:, :3], idx) and torch.equal(idx, copy), "the output must start with the prompt; idx unchanged"
        assert torch.equal(generate(m, idx, 0), idx), "max_new_tokens=0 must return the prompt"

    def test_each_new_token_is_the_argmax_of_its_cropped_context(self):
        generate = gen()
        m = tiny().eval()
        g = torch.Generator().manual_seed(5)
        idx = torch.randint(0, 64, (2, 5), generator=g)
        out = generate(m, idx, 9)  # runs past block_size = 8, so the context must be cropped
        bs = m.config.block_size
        for j in range(5, out.shape[1]):
            ctx = out[:, max(0, j - bs):j]  # the last <= 8 tokens before position j
            with torch.no_grad():
                logits, _ = m(ctx)
            want = logits[:, -1].argmax(-1)
            assert torch.equal(out[:, j], want), (
                f"token {j} is {out[:, j].tolist()}, but the argmax of the model's last-position logits on the "
                f"preceding (at most block_size={bs}) tokens is {want.tolist()}."
            )

    def test_prompt_longer_than_block_size(self):
        generate = gen()
        m = tiny().eval()
        idx = torch.randint(0, 64, (1, 12))  # 12 > block_size 8
        try:
            out = generate(m, idx, 3)
        except AssertionError as e:
            pytest.fail(
                f"generate with a 12-token prompt and block_size 8 hit the model's length assert ({e}): feed only the "
                f"last block_size tokens each step.",
                pytrace=False,
            )
        assert tuple(out.shape) == (1, 15)

    def test_eval_mode_no_grad_and_mode_restored(self):
        generate = gen()
        m = tiny(dropout=0.5)
        m.train()
        idx = torch.randint(0, 64, (2, 3))
        a, b = generate(m, idx, 5), generate(m, idx, 5)
        assert torch.equal(a, b), (
            f"with dropout 0.5 and the model in train mode, two generate calls differ: generate must run the model in "
            f"eval mode."
        )
        assert m.training, "the model was in train mode before generate; it must be back in train mode after"
        m.eval()
        generate(m, idx, 2)
        assert not m.training, "a model in eval mode must stay in eval mode"
        rule = _RuleModel(block_size=4).train()
        generate(rule, torch.tensor([[1, 2]]), 3)
        assert rule.calls and not any(c["grad_enabled"] for c in rule.calls), (
            f"gradient recording was ON while generate called the model (torch.is_grad_enabled() per call: "
            f"{[c['grad_enabled'] for c in rule.calls]}): decorate generate with @torch.no_grad()."
        )
        assert not any(c["training"] for c in rule.calls), "the model must be in eval mode during every call"
        assert rule.training, "a model in train mode before generate must be back in train mode after"

    @pytest.mark.parametrize("kw", [dict(temperature=0.7), dict(top_k=5), dict(top_p=0.9),
                                    dict(generator=torch.Generator()), dict(stop_token=0)])
    def test_sampling_arguments_raise_until_module_17(self, kw):
        generate = gen()  # fetched first, so "not written yet" is not mistaken for the expected error
        m = tiny().eval()
        idx = torch.zeros(1, 2, dtype=torch.long)
        # (2026-12-01: GEN is now gpt.py, which never defines sample_next_token, so the branch below is not
        # taken and Module 09's greedy generate must always raise for these arguments.)
        # (changed 2026-10-13, Module 17) Once Module 17's sample_next_token exists in mygpt/generate.py, these
        # arguments are being implemented there (Module 17's tests check them). While generate still raises
        # NotImplementedError for them (Module 17 Tasks 1-4 done, Tasks 5-6 not yet), this test is SKIPPED, not
        # failed; afterwards it only checks that generate returns the prompt plus up to 3 new tokens.
        if hasattr(importlib.import_module(GEN), "sample_next_token"):
            try:
                out = generate(m, idx, 3, **kw)
            except NotImplementedError:
                pytest.skip(
                    f"Module 17 in progress: sample_next_token exists but generate(..., {kw}) still raises "
                    f"NotImplementedError. Expected until Module 17 Task 5 (sampling) / Task 6 (stop_token)."
                )
            assert out.dtype == torch.long and out.shape[0] == 1 and 2 < out.shape[1] <= 5 and torch.equal(out[:, :2], idx), (
                f"after Module 17, generate(..., {kw}) must return the prompt followed by up to 3 new tokens; observed "
                f"{out.tolist()}"
            )
            return
        with pytest.raises(NotImplementedError):
            generate(m, idx, 3, **kw)

    def test_source_rules(self):
        gen()
        code = _code_only(Path(importlib.import_module(GEN).__file__))
        assert not re.search(r"\btransformers\b", code), "mygpt/model/gpt.py must not use the transformers library"

    def test_greedy_matches_hf_on_real_gpt2(self):
        generate = gen()
        m = pretrained()
        # prompts 0 (the notebook's) and 2 (the longest, 27 tokens); prompt 1 is skipped to keep the suite under 10 s
        for case in [c for c in GOLD["greedy"] if c["prompt_index"] in (0, 2)]:
            ids = GOLD["prompt_ids"][case["prompt_index"]]
            out = generate(m, torch.tensor([ids]), case["max_new_tokens"])
            new = out[0, len(ids):].tolist()
            assert new == case["new_ids"], (
                f"greedy continuation of {GOLD['prompts'][case['prompt_index']]!r}: HF generate(do_sample=False) "
                f"gives {case['new_ids']}, yours {new}. HF text: {case['text']!r}."
            )


# ── download (network) ──────────────────────────────────────────────────────────────────


@pytest.mark.network
def test_download_gpt2_weights():
    """Downloads model.safetensors (548 MB) into ~/.cache/mygpt/gpt2/ if needed and verifies it (provided code)."""
    path = get_gpt2_weights()
    assert path.stat().st_size == 548_105_171 and _sha256(path) == GPT2_WEIGHTS_SHA256
    assert len(HF_PARAM_SHAPES) == 148 and len(HF_BUFFER_SHAPES) == 12
