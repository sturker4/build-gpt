"""Module 03 tests for mygpt/lm_warmup/mlp_manual.py.

Where the expected values come from (details in tests/fixtures/PROVENANCE.md):
1. hand arithmetic (build_dataset on "emma", shown in comments);
2. privately recorded PyTorch random draws/contract scales (init_params fixtures);
3. fixed analytically checked forward examples, then torch.autograd and
   torch.nn.functional as derivative ORACLES through the learner's own forward;
4. Karpathy's makemore part 3 lecture (nn-zero-to-hero 73c3fcc, BatchNorm removed, same
   init and recipe) re-executed privately: per-step losses and dev losses in
   tests/fixtures/m03_makemore_golden.json.

The oracles are imported here to CHECK your answers. You may not use them inside
mygpt/lm_warmup/mlp_manual.py; ``test_no_forbidden_primitives`` enforces that.

Learner names are fetched inside each test with ``learner_attr`` so a name you have not
written yet fails with NotImplementedError("... not written yet").
"""

import dataclasses
import inspect
import json
import math
import random
import string
import time
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F

from mygpt_support.data import load_names
from mygpt_support.gradcheck import INTERMEDIATE_KEYS, PARAM_KEYS, autograd_reference
from mygpt_support.testing import learner_attr

MOD = "mygpt.lm_warmup.mlp_manual"
GOLDEN = json.loads((Path(__file__).parent / "fixtures" / "m03_makemore_golden.json").read_text())
FORWARD_CASES = json.loads((Path(__file__).parent / "fixtures" / "m03_analytic_forward.json").read_text())["cases"]
INIT_CASES = torch.load(Path(__file__).parent / "fixtures" / "m03_init_params.pt", weights_only=True)

# names.txt vocabulary, as Module 02's build_vocab produces it: "." = 0, "a".."z" = 1..26
STOI = {".": 0, **{c: i + 1 for i, c in enumerate(string.ascii_lowercase)}}
CACHE_KEYS = {"X", "emb", "embcat", "hpreact", "h", "logits", "probs"}


def fn(name):
    return learner_attr(MOD, name, "M03")


def _fmt(t):
    return f"shape={tuple(t.shape)} dtype={t.dtype}"


_DATA: dict = {}


def _splits():
    """makemore's split: shuffle names with random.seed(42), 80% / 10% / 10%, built with YOUR build_dataset."""
    if "splits" not in _DATA:
        words = load_names()
        random.Random(42).shuffle(words)  # identical to random.seed(42); random.shuffle(words)
        n1, n2 = int(0.8 * len(words)), int(0.9 * len(words))
        bd = fn("build_dataset")
        _DATA["splits"] = (bd(words[:n1], STOI, 3), bd(words[n1:n2], STOI, 3), bd(words[n2:], STOI, 3))
    return _DATA["splits"]


def _random_params(seed, dtype=torch.float64, V=27, T=3, E=10, H=200, scale=0.5):
    """Generic (not init_params) parameters: moderate random values everywhere, so every gradient is sizable."""
    g = torch.Generator().manual_seed(seed)
    return {
        "C": torch.randn(V, E, generator=g).to(dtype),
        "W1": (torch.randn(T * E, H, generator=g) * 0.3).to(dtype),
        "b1": (torch.randn(H, generator=g) * scale).to(dtype),
        "W2": (torch.randn(H, V, generator=g) * scale).to(dtype),
        "b2": (torch.randn(V, generator=g) * scale).to(dtype),
    }


def _random_batch(seed, N, V=27, T=3):
    g = torch.Generator().manual_seed(seed)
    return torch.randint(0, V, (N, T), generator=g), torch.randint(0, V, (N,), generator=g)


def _check_grads(params, X, Y, atol, label):
    loss, cache = fn("forward")(params, X, Y)
    grads = fn("backward")(params, cache, Y)
    _, ref = autograd_reference(params, X, Y)
    missing = [k for k in PARAM_KEYS if k not in grads]
    assert not missing, f"backward's result is missing keys {missing}; it must have {list(PARAM_KEYS)}"
    report, bad = [], []
    for k in PARAM_KEYS:
        if grads[k].shape != ref[k].shape:
            bad.append(k)
            report.append(f"  {k:3s}: shape {tuple(grads[k].shape)}, expected {tuple(ref[k].shape)}")
            continue
        d = (grads[k].to(ref[k].dtype) - ref[k]).abs().max().item()
        report.append(f"  {k:3s}: maxdiff {d:.2e}")
        if not d <= atol:
            bad.append(k)
    assert not bad, (
        f"{label}: parameter gradients differ from torch.autograd (tolerance {atol:.0e}) for {bad}:\n"
        + "\n".join(report)
        + f"\nWork backwards from the loss: the first wrong one in the order W2/b2, W1/b1, C is where to look. "
        f"Use cmp() with autograd_reference in the notebook (notebook §8)."
    )


# ── Rule enforcement ──────────────────────────────────────────────────────────


def test_no_forbidden_primitives():
    import importlib

    fn("forward")  # "not written yet" until forward exists
    src = inspect.getsource(importlib.import_module(MOD))
    forbidden = [
        "requires_grad", ".backward(", "autograd", "torch.func", "functional", "cross_entropy",
        ".softmax(", "torch.softmax", "log_softmax", "nll_loss", "torch.nn", "gradcheck",
    ]
    found = [s for s in forbidden if s in src]
    assert not found, (
        f"mygpt/lm_warmup/mlp_manual.py contains {found}. In Module 03 every gradient is derived and written "
        "by hand: no PyTorch automatic differentiation, nothing from torch.nn or its helper submodule, no "
        "ready-made softmax/cross-entropy, and no import of the gradient-check helpers (they are the "
        "referee, used only in the notebook and the tests). Remove them, even from comments. notebook §10."
    )


# ── Task 1: build_dataset ─────────────────────────────────────────────────────


class TestBuildDataset:
    def test_emma_by_hand(self):
        # "emma" + ".", ids e=5 m=13 a=1 ".", context starts [0, 0, 0]:
        #   [0, 0, 0] -> e(5)   then context [0, 0, 5]
        #   [0, 0, 5] -> m(13)  then [0, 5, 13]
        #   [0, 5, 13] -> m(13) then [5, 13, 13]
        #   [5, 13, 13] -> a(1) then [13, 13, 1]
        #   [13, 13, 1] -> .(0)
        X, Y = fn("build_dataset")(["emma"], STOI, 3)
        eX = torch.tensor([[0, 0, 0], [0, 0, 5], [0, 5, 13], [5, 13, 13], [13, 13, 1]])
        eY = torch.tensor([5, 13, 13, 1, 0])
        assert X.dtype == torch.int64 and Y.dtype == torch.int64, (
            f"X and Y must be int64, observed {X.dtype}, {Y.dtype}."
        )
        assert X.shape == (5, 3) and Y.shape == (5,), (
            f"'emma' gives len + 1 = 5 rows: expected X (5, 3), Y (5,); observed {_fmt(X)}, {_fmt(Y)}. "
            f"Did you include the final '.' target?"
        )
        assert torch.equal(X, eX) and torch.equal(Y, eY), (
            f"build_dataset(['emma'], stoi, 3):\n  expected X\n{eX}\n  observed X\n{X}\n"
            f"  expected Y {eY.tolist()}, observed {Y.tolist()}."
        )

    def test_two_words_block_size_2(self):
        # stoi . a b c = 0 1 2 3, block_size 2
        #   "ab": [0,0]->a(1), [0,1]->b(2), [1,2]->.(0)     "c": [0,0]->c(3), [0,3]->.(0)
        stoi = {".": 0, "a": 1, "b": 2, "c": 3}
        X, Y = fn("build_dataset")(["ab", "c"], stoi, 2)
        eX = torch.tensor([[0, 0], [0, 1], [1, 2], [0, 0], [0, 3]])
        eY = torch.tensor([1, 2, 0, 3, 0])
        assert torch.equal(X, eX) and torch.equal(Y, eY), (
            f"build_dataset(['ab', 'c'], stoi, block_size=2):\n  expected X {eX.tolist()}, Y {eY.tolist()}\n"
            f"  observed X {X.tolist()}, Y {Y.tolist()}\nThe context resets to all '.' at the start of EVERY "
            f"word, and block_size sets the row length."
        )

    def test_uses_the_given_stoi(self):
        stoi = {".": 0, "b": 1, "a": 2}
        X, Y = fn("build_dataset")(["ab"], stoi, 3)
        assert X.tolist() == [[0, 0, 0], [0, 0, 2], [0, 2, 1]] and Y.tolist() == [2, 1, 0], (
            f"with stoi {stoi}, 'ab' must give X [[0,0,0],[0,0,2],[0,2,1]], Y [2,1,0]; observed "
            f"X {X.tolist()}, Y {Y.tolist()}. Look ids up in the stoi argument."
        )

    def test_names_row_count_and_order(self):
        words = load_names()
        X, Y = fn("build_dataset")(words, STOI, 3)
        # 196,113 letters + 32,033 final '.' targets = 228,146 rows (= Module 02's bigram count)
        assert X.shape == (228_146, 3) and Y.shape == (228_146,), (
            f"names.txt must give 228,146 rows (one per character plus one '.' per name); observed {_fmt(X)}, "
            f"{_fmt(Y)}."
        )
        assert int((Y == 0).sum()) == 32_033, f"every name ends once, so Y has 32,033 zeros; observed {int((Y == 0).sum())}"
        assert X[:5].tolist() == [[0, 0, 0], [0, 0, 5], [0, 5, 13], [5, 13, 13], [13, 13, 1]], (
            f"rows must follow word order; the first name is 'emma', but the first 5 rows are {X[:5].tolist()}"
        )

    def test_block_size_1_gives_the_bigrams(self):
        # With a 1-character context, (X[:, 0], Y) are exactly Module 02's 228,146 bigrams, in order.
        # Independent construction: ".emma.olivia....." has exactly those pairs as neighbours.
        words = load_names()
        s = torch.tensor([STOI[c] for c in "." + ".".join(words) + "."])
        X, Y = fn("build_dataset")(words, STOI, 1)
        assert X.shape == (228_146, 1), f"block_size=1 must give X of shape (228146, 1); observed {_fmt(X)}"
        assert torch.equal(X[:, 0], s[:-1]) and torch.equal(Y, s[1:]), (
            f"with block_size=1 the rows must be the bigrams of every name in order; first mismatch at row "
            f"{int((X[:, 0] != s[:-1]).nonzero()[0]) if not torch.equal(X[:, 0], s[:-1]) else int((Y != s[1:]).nonzero()[0])}. "
            f""
        )


# ── Task 1b: split_words ──────────────────────────────────────────────────────


class TestSplitWords:
    def test_ten_words_sizes_and_partition(self):
        # n = 10: int(0.8 * 10) = 8, int(0.9 * 10) = 9 -> 8 / 1 / 1
        words = [f"w{i}" for i in range(10)]
        parts = fn("split_words")(words, seed=0)
        assert isinstance(parts, tuple) and len(parts) == 3, (
            f"split_words must return a tuple (train, dev, test); observed {type(parts).__name__} of length "
            f"{len(parts) if hasattr(parts, '__len__') else '?'}"
        )
        sizes = [len(p) for p in parts]
        assert sizes == [8, 1, 1], (
            f"10 words must split 8 / 1 / 1 (cuts at int(0.8 * n) = 8 and int(0.9 * n) = 9); observed {sizes}. "
            f""
        )
        assert sorted(parts[0] + parts[1] + parts[2]) == sorted(words), (
            f"the three splits together must contain every word exactly once; observed {parts}"
        )

    def test_does_not_modify_input(self):
        words = load_names()
        before = list(words)
        fn("split_words")(words, seed=42)
        assert words == before, (
            f"split_words changed the list you passed in (random.shuffle works in place). Shuffle a copy. "
            f""
        )

    def test_matches_makemore_split_on_names(self):
        # Oracle: makemore's split, random.seed(42); random.shuffle(words); cut 80% / 10% / 10%.
        words = load_names()
        ref = list(words)
        random.Random(42).shuffle(ref)  # identical order to random.seed(42); random.shuffle(ref)
        n1, n2 = int(0.8 * len(ref)), int(0.9 * len(ref))
        tr, dev, te = fn("split_words")(words, seed=42)
        sizes = [len(tr), len(dev), len(te)]
        assert sizes == [25_626, 3_203, 3_204], (
            f"names.txt (32,033 names) must split 25,626 / 3,203 / 3,204; observed {sizes}. "
            f""
        )
        assert (list(tr), list(dev), list(te)) == (ref[:n1], ref[n1:n2], ref[n2:]), (
            f"right sizes, wrong order: the first train names should be {ref[:3]}, observed {list(tr)[:3]}. "
            f"Seed with the seed argument, shuffle once, then cut."
        )
        # each name gives len + 1 rows in build_dataset
        rows = [sum(len(w) + 1 for w in p) for p in (tr, dev, te)]
        assert rows == [182_625, 22_655, 22_866], f"row counts {rows}, expected [182625, 22655, 22866]"

    def test_seed_is_used(self):
        words = load_names()[:200]
        a = fn("split_words")(words, seed=42)
        b = fn("split_words")(words, seed=42)
        c = fn("split_words")(words, seed=7)
        assert a == b, f"the same seed must give the same split every call."
        assert a != c, f"seed 7 gave the same split as seed 42: use the seed argument."


# ── Task 2: MLPConfig ─────────────────────────────────────────────────────────


class TestMLPConfig:
    def test_dataclass_fields_and_defaults(self):
        MLPConfig = fn("MLPConfig")
        assert dataclasses.is_dataclass(MLPConfig), f"MLPConfig must be a @dataclass."
        names = [f.name for f in dataclasses.fields(MLPConfig)]
        assert names == ["vocab_size", "block_size", "n_embd", "n_hidden"], (
            f"fields must be exactly vocab_size, block_size, n_embd, n_hidden in that order; observed {names}"
        )
        cfg = MLPConfig(27)
        assert (cfg.vocab_size, cfg.block_size, cfg.n_embd, cfg.n_hidden) == (27, 3, 10, 200), (
            f"MLPConfig(27) must give defaults block_size=3, n_embd=10, n_hidden=200; observed {cfg}"
        )
        cfg2 = MLPConfig(vocab_size=5, block_size=2, n_embd=4, n_hidden=7)
        assert (cfg2.block_size, cfg2.n_embd, cfg2.n_hidden) == (2, 4, 7), f"keyword fields not stored: {cfg2}"


# ── Task 3: init_params ───────────────────────────────────────────────────────


class TestInitParams:
    def test_keys_shapes_dtype(self):
        cfg = fn("MLPConfig")(27)
        P = fn("init_params")(cfg, torch.Generator().manual_seed(0))
        assert isinstance(P, dict) and set(P) == set(PARAM_KEYS), (
            f"init_params must return a dict with exactly the keys {list(PARAM_KEYS)}; observed "
            f"{sorted(P) if isinstance(P, dict) else type(P).__name__}"
        )
        shapes = {"C": (27, 10), "W1": (30, 200), "b1": (200,), "W2": (200, 27), "b2": (27,)}
        for k, s in shapes.items():
            assert tuple(P[k].shape) == s and P[k].dtype == torch.float32, (
                f"{k}: expected shape {s} float32, observed {_fmt(P[k])}."
            )
        assert sum(p.numel() for p in P.values()) == 11_897, "the default model has 11,897 parameters"

    @pytest.mark.parametrize("dims,seed", [((27, 3, 10, 200), 2147483647), ((5, 2, 3, 4), 7)])
    def test_exact_values_from_contract(self, dims, seed):
        V, T, E, H = dims
        cfg = fn("MLPConfig")(vocab_size=V, block_size=T, n_embd=E, n_hidden=H)
        P = fn("init_params")(cfg, torch.Generator().manual_seed(seed))
        exp = INIT_CASES[f'{V},{T},{E},{H},{seed}']
        for k in PARAM_KEYS:
            assert P[k].shape == exp[k].shape and torch.allclose(P[k], exp[k], atol=1e-6, rtol=0), (
                f"{k} (V,T,E,H = {dims}, seed {seed}) differs from the contract formula: observed {_fmt(P[k])}, "
                f"first values {P[k].flatten()[:3].tolist()} vs expected {exp[k].flatten()[:3].tolist()}. "
                f"Draw C, W1, b1, W2 from the generator in exactly that order, with exactly the shapes and "
                f"scales in the contract; b2 is zeros (no draw)."
            )

# ── Task 4: forward ───────────────────────────────────────────────────────────


class TestForward:
    def test_init_scale_on_real_data(self):
        (Xtr, Ytr), _, _ = _splits()
        P = fn("init_params")(fn("MLPConfig")(27), torch.Generator().manual_seed(2147483647))
        _, cache = fn("forward")(P, Xtr, Ytr)
        std = cache["hpreact"].std().item()
        sat = (cache["h"].abs() > .99).float().mean().item()
        assert 1.3 <= std <= 2., (
            f'Initial pre-activation std should be in [1.3,2.0], observed {std:.3f}; '
            f'check initialization scale.'
        )
        assert sat < .2, f'Initial saturated fraction should be <.2, observed {sat:.3f}. See notebook §6.'

    def test_cache_keys_and_shapes(self):
        P = _random_params(1, torch.float32)
        X, Y = _random_batch(2, 8)
        loss, cache = fn("forward")(P, X, Y)
        assert isinstance(cache, dict) and set(cache) == CACHE_KEYS, (
            f"cache must have exactly the keys {sorted(CACHE_KEYS)}; observed "
            f"{sorted(cache) if isinstance(cache, dict) else type(cache).__name__}."
        )
        shapes = {"X": (8, 3), "emb": (8, 3, 10), "embcat": (8, 30), "hpreact": (8, 200), "h": (8, 200),
                  "logits": (8, 27), "probs": (8, 27)}
        for k, s in shapes.items():
            assert tuple(cache[k].shape) == s, f"cache['{k}']: expected shape {s}, observed {_fmt(cache[k])}"
        assert torch.equal(cache["X"], X), "cache['X'] must be the input X itself"
        assert loss.shape == (), f"loss must be a 0-D tensor, observed {_fmt(loss)}"

    @pytest.mark.parametrize('case', FORWARD_CASES, ids=[c['name'] for c in FORWARD_CASES])
    def test_fixed_analytic_forward_values(self, case):
        P = {k: torch.tensor(v, dtype=torch.float64) for k, v in case['params'].items()}
        X, Y = torch.tensor(case['X']), torch.tensor(case['Y'])
        loss, cache = fn("forward")(P, X, Y)
        for key, values in case['cache'].items():
            expected = torch.tensor(values, dtype=torch.float64)
            assert cache[key].shape == expected.shape and torch.allclose(cache[key], expected, atol=1e-12, rtol=0), (
                f"{case['name']}: cache[{key!r}] differs from the hand-checked fixed values. "
                f"Expected {expected.tolist()}, observed {cache[key].tolist()}."
            )
        assert abs(loss.item()-case['loss']) < 1e-12, (
            f"{case['name']}: expected hand/library-checked loss {case['loss']}, observed {loss.item()}."
        )

    def test_loss_and_probs_match_oracle(self):
        P = _random_params(5, torch.float32)
        X, Y = _random_batch(6, 32)
        loss, c = fn("forward")(P, X, Y)
        oracle = F.cross_entropy(c["logits"], Y).item()
        assert abs(loss.item() - oracle) < 1e-5, (
            f"loss {loss.item():.6f}; F.cross_entropy on your logits {oracle:.6f} (tolerance 1e-5). "
            f"Architecture is checked separately by fixed analytic fixtures."
        )
        sums = c["probs"].sum(dim=1)
        assert torch.allclose(sums, torch.ones(32), atol=1e-5), f"every probs row must sum to 1; observed {sums[:4].tolist()}..."
        assert torch.allclose(c["probs"], F.softmax(c["logits"], dim=1), atol=1e-6), (
            "cache['probs'] must be the softmax of cache['logits'] along dim 1"
        )

    def test_stable_with_large_logits(self):
        P = _random_params(7, torch.float32)
        X, Y = _random_batch(8, 10)
        loss0, _ = fn("forward")(P, X, Y)
        P_shift = dict(P, b2=P["b2"] + 1000.0)  # adds 1000 to every logit: softmax is unchanged
        loss1, c1 = fn("forward")(P_shift, X, Y)
        assert torch.isfinite(loss1) and torch.isfinite(c1["probs"]).all(), (
            f"with every logit near 1000 the loss became {loss1.item()}; subtract each row's max before exp "
            f"(Module 00 §4)."
        )
        assert abs(loss1.item() - loss0.item()) < 1e-4, (
            f"adding 1000 to every logit must not change the loss: {loss0.item():.6f} vs {loss1.item():.6f}"
        )

    def test_float64_and_params_untouched(self):
        P = _random_params(9, torch.float64)
        before = {k: v.clone() for k, v in P.items()}
        X, Y = _random_batch(10, 5)
        loss, c = fn("forward")(P, X, Y)
        assert loss.dtype == torch.float64 and c["probs"].dtype == torch.float64, (
            f"with float64 params the loss and cache must be float64; observed {loss.dtype}, {c['probs'].dtype}. "
            f"Do not hard-code float32 (e.g. in a one-hot matrix)."
        )
        assert all(torch.equal(P[k], before[k]) for k in P), "forward modified a parameter in place; it must only read them"


# ── Task 5: backward ──────────────────────────────────────────────────────────


class TestBackward:
    def test_reference_reports_disconnected_cache(self, monkeypatch):
        import importlib

        learner = importlib.import_module(MOD)
        original_forward = fn('forward')
        P = _random_params(1, torch.float64)
        X, Y = _random_batch(2, 3)

        def disconnected(params, Xb, Yb):
            loss, cache = original_forward(params, Xb, Yb)
            cache['emb'] = cache['emb'].clone()  # differentiable copy, but not an ancestor of logits
            return loss, cache

        monkeypatch.setattr(learner, 'forward', disconnected)
        with pytest.raises(ValueError, match='Cached intermediates.*demb.*not used'):
            autograd_reference(P, X, Y)

    def test_reference_uses_your_forward_without_mutating_params(self, monkeypatch):
        import importlib

        learner = importlib.import_module(MOD)
        original_forward = fn('forward')
        calls = []
        P = _random_params(2, torch.float64)
        before = {k: v.clone() for k, v in P.items()}
        X, Y = _random_batch(3, 4)

        def recorder(params, Xb, Yb):
            calls.append(1)
            assert all(params[k] is not P[k] and params[k].requires_grad for k in PARAM_KEYS)
            return original_forward(params, Xb, Yb)

        monkeypatch.setattr(learner, 'forward', recorder)
        autograd_reference(P, X, Y)
        assert calls == [1], 'Gradient checker must differentiate your forward, not contain a second MLP implementation.'
        assert all(torch.equal(P[k], before[k]) and P[k].grad is None for k in PARAM_KEYS)

    def test_keys_shapes_dtypes(self):
        P = _random_params(11, torch.float32)
        X, Y = _random_batch(12, 6)
        _, cache = fn("forward")(P, X, Y)
        grads = fn("backward")(P, cache, Y)
        assert isinstance(grads, dict) and set(PARAM_KEYS) <= set(grads), (
            f"backward must return a dict with keys {list(PARAM_KEYS)}; observed "
            f"{sorted(grads) if isinstance(grads, dict) else type(grads).__name__}"
        )
        extra = [k for k in grads if k not in PARAM_KEYS and not k.startswith("d")]
        assert not extra, f"extra keys must start with 'd' (gradients of intermediates); observed {extra}"
        for k in PARAM_KEYS:
            assert grads[k].shape == P[k].shape and grads[k].dtype == P[k].dtype, (
                f"gradient for {k} must have the parameter's shape {tuple(P[k].shape)} and dtype {P[k].dtype}; "
                f"observed {_fmt(grads[k])}. A bias gradient is (H,) or (V,), not (N, H)."
            )

    def test_matches_autograd_float64_batch32(self):
        P = _random_params(13, torch.float64)
        X, Y = _random_batch(14, 32)
        _check_grads(P, X, Y, 1e-9, "float64, N=32, random parameters")

    def test_matches_autograd_float32_at_init(self):
        (Xtr, Ytr), _, _ = _splits()
        P = fn("init_params")(fn("MLPConfig")(27), torch.Generator().manual_seed(2147483647))
        ix = torch.randint(0, Xtr.shape[0], (32,), generator=torch.Generator().manual_seed(15))
        _check_grads(P, Xtr[ix], Ytr[ix], 1e-5, "float32, N=32, init_params on real data")

    def test_single_example(self):
        P = _random_params(16, torch.float64)
        X, Y = torch.tensor([[3, 9, 1]]), torch.tensor([4])
        _check_grads(P, X, Y, 1e-9, "float64, N=1 (one example)")

    def test_repeated_ids_accumulate_in_dC(self):
        # id 0 appears 6 times (3 in row 0, 2 in row 1, 1 in row 2) and id 5 four times.
        # dC[0] must be the SUM of the 6 corresponding rows of d(emb); an indexed assignment
        # like `dC[X] = demb` keeps only one of them.
        P = _random_params(17, torch.float64)
        X = torch.tensor([[0, 0, 0], [0, 0, 5], [0, 5, 13], [5, 5, 13]])
        Y = torch.tensor([5, 13, 13, 1])
        _, cache = fn("forward")(P, X, Y)
        grads = fn("backward")(P, cache, Y)
        _, ref = autograd_reference(P, X, Y)
        diff = (grads["C"] - ref["C"]).abs().max(dim=1).values
        bad_rows = [i for i in range(27) if diff[i] > 1e-9]
        assert not bad_rows, (
            f"dC is wrong in rows {bad_rows} (ids used more than once in X: 0 x6, 5 x4, 13 x2). Each row of C "
            f"must receive the SUM of the gradients of every position that looked it up; rows never looked up "
            f"get 0. See notebook §8 'Embedding lookup'."
        )

    def test_intermediate_grads_if_present(self):
        P = _random_params(18, torch.float64)
        X, Y = _random_batch(19, 32)
        _, cache = fn("forward")(P, X, Y)
        grads = fn("backward")(P, cache, Y)
        _, ref = autograd_reference(P, X, Y)
        present = [k for k in INTERMEDIATE_KEYS if k in grads]
        report, bad = [], []
        for k in present:
            if grads[k].shape != ref[k].shape:
                bad.append(k)
                report.append(f"  {k}: shape {tuple(grads[k].shape)}, expected {tuple(ref[k].shape)}")
                continue
            d = (grads[k] - ref[k]).abs().max().item()
            report.append(f"  {k}: maxdiff {d:.2e}")
            if not d <= 1e-9:
                bad.append(k)
        assert not bad, (
            "intermediate gradients you returned differ from torch.autograd (float64, tolerance 1e-9):\n"
            + "\n".join(report)
            + f"\nThe first wrong one in the order dlogits, dh, dhpreact, dembcat, demb is the step to fix. "
            f""
        )


# ── Task 6: train ─────────────────────────────────────────────────────────────


class TestTrain:
    def test_returns_losses_and_calls_schedule(self):
        (Xtr, Ytr), _, _ = _splits()
        P = fn("init_params")(fn("MLPConfig")(27), torch.Generator().manual_seed(1))
        calls = []

        def sched(step):
            calls.append(step)
            return 0.1

        losses = fn("train")(P, Xtr, Ytr, 5, 32, sched, torch.Generator().manual_seed(2))
        assert isinstance(losses, list) and len(losses) == 5 and all(isinstance(x, float) for x in losses), (
            f"train must return a list of `steps` Python floats; observed {losses!r}. Use .item(). "
            f""
        )
        assert calls == [0, 1, 2, 3, 4], f"lr_schedule must be called once per step with 0, 1, ..., steps-1; observed {calls}"

    def test_batch_stream_with_zero_learning_rate(self):
        (Xtr, Ytr), _, _ = _splits()
        P = fn("init_params")(fn("MLPConfig")(27), torch.Generator().manual_seed(3))
        before = {k: v.clone() for k, v in P.items()}
        losses = fn("train")(P, Xtr, Ytr, 4, 16, lambda step: 0.0, torch.Generator().manual_seed(4))
        assert all(torch.equal(P[k], before[k]) for k in P), "with lr 0 the parameters must not change"
        g = torch.Generator().manual_seed(4)
        expected = []
        for _ in range(4):
            ix = torch.randint(0, Xtr.shape[0], (16,), generator=g)
            expected.append(autograd_reference(P, Xtr[ix], Ytr[ix])[0])
        assert all(abs(a - b) < 1e-5 for a, b in zip(losses, expected)), (
            f"with lr 0, loss k must be the loss of the k-th minibatch drawn as "
            f"torch.randint(0, X.shape[0], (batch_size,), generator=generator):\n  expected {expected}\n"
            f"  observed {losses}\nOne randint per step, no other use of the generator."
        )

    def test_matches_makemore_first_10_steps(self):
        # makemore part 3 (BatchNorm removed): same split, same init, lr 0.1, batch 32, and the
        # generator shared between init and batches. Upstream also draws b2 = randn(27) * 0 from
        # it, so we make the same throwaway draw before training to get the same batches.
        (Xtr, Ytr), _, _ = _splits()
        g = torch.Generator().manual_seed(2147483647)
        P = fn("init_params")(fn("MLPConfig")(27), g)
        torch.randn(27, generator=g)
        losses = fn("train")(P, Xtr, Ytr, 10, 32, lambda step: 0.1, g)
        exp = GOLDEN["upstream_first10"]
        diffs = [abs(a - b) for a, b in zip(losses, exp)]
        assert len(losses) == 10 and max(diffs) < 1e-4, (
            f"first 10 minibatch losses vs makemore (BatchNorm removed):\n  expected {[round(x, 5) for x in exp]}\n"
            f"  observed {[round(x, 5) for x in losses]}\nStep 0 wrong: forward or batch sampling. Step 0 right, "
            f"step 1 wrong: the update (sign, lr, in place) or a gradient."
        )

    def test_dev_loss_after_5000_steps(self):
        (Xtr, Ytr), (Xdev, Ydev), _ = _splits()
        g = torch.Generator().manual_seed(2147483647)
        P = fn("init_params")(fn("MLPConfig")(27), g)
        t0 = time.perf_counter()
        losses = fn("train")(P, Xtr, Ytr, 5000, 32, lambda step: 0.1 if step < 4000 else 0.01, g)
        elapsed = time.perf_counter() - t0
        dev = autograd_reference(P, Xdev, Ydev)[0]
        assert dev < 2.30, (
            f"dev loss after 5000 steps (batch 32, lr 0.1 then 0.01 from step 4000) should be < 2.30 "
            f"(reference and makemore: {GOLDEN['dev_after_5000']:.4f}; bigram model: about 2.45); observed "
            f"{dev:.4f}. Training loss every 1000 steps: {[round(x, 3) for x in losses[::1000]]}. "
            f""
        )
        assert elapsed < 60, f"5000 steps took {elapsed:.1f} s (reference about 1 s); avoid Python loops over N"

    def test_overfits_one_batch(self):
        # The first 32 rows of names.txt: emma, olivia, ava, isabella, sophia. Five rows share the
        # context "..." with five different targets, so the best possible mean loss is
        # 5 * ln 5 / 32 = 0.2515 (reference run: 0.27 after 300 steps).
        X, Y = fn("build_dataset")(load_names()[:5], STOI, 3)
        P = fn("init_params")(fn("MLPConfig")(27), torch.Generator().manual_seed(42))
        fn("train")(P, X, Y, 300, 32, lambda step: 0.1, torch.Generator().manual_seed(0))
        final = autograd_reference(P, X, Y)[0]
        assert final < 0.5, (
            f"300 steps on the same 32 examples should drive their loss below 0.5 (floor 0.2515, reference "
            f"0.27); observed {final:.4f}. A model that cannot memorize 32 examples has a gradient or update "
            f"bug."
        )


@pytest.mark.slow
class TestTrainSlow:
    def test_lecture_recipe_200k_steps(self):
        (Xtr, Ytr), (Xdev, Ydev), _ = _splits()
        g = torch.Generator().manual_seed(2147483647)
        P = fn("init_params")(fn("MLPConfig")(27), g)
        fn("train")(P, Xtr, Ytr, 200_000, 32, lambda step: 0.1 if step < 100_000 else 0.01, g)
        dev = autograd_reference(P, Xdev, Ydev)[0]
        assert dev < 2.15, (
            f"after makemore's full recipe (200,000 steps) the dev loss should be < 2.15 "
            f"(reference and makemore: {GOLDEN['dev_after_200000']:.4f}); observed {dev:.4f}"
        )
