"""Module 02 tests for mygpt/lm_warmup/bigram.py.

Expected numbers come from three independent sources (details in tests/fixtures/PROVENANCE.md):
1. hand arithmetic on the 5-word list TINY (shown in the comments),
2. torch.nn.functional.cross_entropy and torch.autograd as ORACLES (torch 2.14.0, CPU),
3. Karpathy's makemore bigram lecture recipe run on names.txt (mean NLL 2.454577 with
   smoothing 1; the five seeded samples "cexze", "momasurailezitynn", ...).

The oracles are imported here to CHECK your answers. You may not use them inside
mygpt/lm_warmup/bigram.py; ``test_no_forbidden_primitives`` enforces that.

Learner names are fetched inside each test with ``learner_attr`` so a function you have
not written yet fails with NotImplementedError("... not written yet") instead of hiding
every other test behind an ImportError.
"""

import inspect
import math
import string
import time

import pytest
import torch
import torch.nn.functional as F

from mygpt_support.data import load_names
from mygpt_support.testing import learner_attr

MOD = "mygpt.lm_warmup.bigram"

TINY = ["ab", "ba", "aa", "b", "abb"]
TINY_STOI = {".": 0, "a": 1, "b": 2}
# The 15 bigrams of TINY, as (current id, next id), word by word:
#   "ab"  -> .a ab b.      "ba" -> .b ba a.      "aa" -> .a aa a.
#   "b"   -> .b b.         "abb" -> .a ab bb b.
TINY_XS = torch.tensor([0, 1, 2, 0, 2, 1, 0, 1, 1, 0, 2, 0, 1, 2, 2])
TINY_YS = torch.tensor([1, 2, 0, 2, 1, 0, 1, 1, 0, 2, 0, 1, 2, 2, 0])
# Counting those bigrams (row = current char, column = next char):
#   row ".": ".a" x3, ".b" x2           -> [0, 3, 2]
#   row "a": "a." x2, "aa" x1, "ab" x2  -> [2, 1, 2]
#   row "b": "b." x3, "ba" x1, "bb" x1  -> [3, 1, 1]
TINY_COUNTS = torch.tensor([[0, 3, 2], [2, 1, 2], [3, 1, 1]], dtype=torch.int64)

NAMES_NLL_SMOOTH1 = 2.454577  # makemore recipe on names.txt, smoothing 1 (tests/fixtures/PROVENANCE.md)


def fn(name):
    return learner_attr(MOD, name, "M02")


def _fmt(t: torch.Tensor) -> str:
    return f"shape={tuple(t.shape)} dtype={t.dtype}"


_CACHE: dict = {}


def _names_model():
    """(words, stoi, itos, counts, P) on names.txt built with YOUR functions (cached)."""
    if "model" not in _CACHE:
        words = load_names()
        stoi, itos = fn("build_vocab")(words)
        counts = fn("count_bigrams")(words, stoi)
        # clone(): an in-place bug in bigram_probs must not corrupt counts and be blamed on count_bigrams
        P = fn("bigram_probs")(counts.clone(), smoothing=1)
        _CACHE["model"] = (words, stoi, itos, counts, P)
    return _CACHE["model"]


def _all_name_pairs():
    """Every bigram of names.txt as (xs, ys) id tensors, built WITHOUT your code.

    Harness trick (different from what count_bigrams has to do): joining all names with
    "." and adding one "." at each end gives ".emma.olivia.ava...." whose consecutive
    character pairs are exactly all the bigrams, because each inner "." is the end of one
    name and the start of the next. Ids: "." = 0, "a".."z" = 1..26 (= build_vocab's order).
    """
    if "pairs" not in _CACHE:
        ids = {".": 0, **{c: i + 1 for i, c in enumerate(string.ascii_lowercase)}}
        s = torch.tensor([ids[c] for c in "." + ".".join(load_names()) + "."])
        _CACHE["pairs"] = (s[:-1].clone(), s[1:].clone())
    return _CACHE["pairs"]


# ── Rule enforcement ──────────────────────────────────────────────────────────


def test_no_forbidden_primitives():
    import mygpt.lm_warmup.bigram as bigram_module

    src = inspect.getsource(bigram_module)
    forbidden = [
        "requires_grad", ".backward(", "autograd", "torch.func", "functional",
        "F.cross_entropy", "F.softmax", "torch.softmax", ".softmax(", "log_softmax",
        "CrossEntropyLoss", "nll_loss", "NLLLoss", "nn.Softmax",
    ]
    found = [s for s in forbidden if s in src]
    assert not found, (
        f"mygpt/lm_warmup/bigram.py contains {found}. In Module 02 the gradient is derived and "
        "written by hand, and the loss is built from basic tensor operations (or your own "
        "Module 00 softmax/one_hot). PyTorch's automatic differentiation and its ready-made "
        "softmax/cross-entropy are used only as oracles in these tests. Remove them, even "
        "from comments. See notebook §11 'Rules'."
    )


# ── Task 1: build_vocab ───────────────────────────────────────────────────────


class TestBuildVocab:
    def test_dot_first_then_sorted(self):
        stoi, itos = fn("build_vocab")(["emma", "ava"])
        expected = {".": 0, "a": 1, "e": 2, "m": 3, "v": 4}
        assert stoi == expected, (
            f"build_vocab(['emma', 'ava']) stoi:\n  expected {expected}\n  observed {stoi}\n"
            f"'.' must be 0, then the distinct characters in sorted order from 1."
        )
        assert itos == {i: c for c, i in expected.items()}, (
            f"itos must be the inverse of stoi; observed {itos}."
        )

    def test_tiny_list(self):
        stoi, itos = fn("build_vocab")(TINY)
        assert stoi == TINY_STOI, f"build_vocab(TINY) stoi: expected {TINY_STOI}, observed {stoi}"
        assert itos == {0: ".", 1: "a", 2: "b"}, f"build_vocab(TINY) itos observed {itos}"

    def test_names_has_27_symbols(self):
        stoi, itos = fn("build_vocab")(load_names())
        assert isinstance(stoi, dict) and isinstance(itos, dict), (
            f"build_vocab must return two plain dicts, observed {type(stoi).__name__}, {type(itos).__name__}"
        )
        assert len(stoi) == 27 and len(itos) == 27, (
            f"names.txt uses 26 letters, plus '.', so V = 27; observed len(stoi)={len(stoi)}, len(itos)={len(itos)}. "
            f""
        )
        assert stoi["."] == 0 and stoi["a"] == 1 and stoi["z"] == 26 and itos[26] == "z", (
            f"expected '.'->0, 'a'->1, 'z'->26; observed '.'->{stoi.get('.')}, 'a'->{stoi.get('a')}, 'z'->{stoi.get('z')}"
        )


# ── Task 2: count_bigrams ─────────────────────────────────────────────────────


class TestCountBigrams:
    def test_single_word(self):
        out = fn("count_bigrams")(["ab"], TINY_STOI)
        expected = torch.tensor([[0, 1, 0], [0, 0, 1], [1, 0, 0]])
        assert out.shape == (3, 3), f"expected (V, V) = (3, 3), observed {_fmt(out)}."
        assert out.dtype == torch.int64, f"expected dtype int64, observed {out.dtype}."
        assert torch.equal(out, expected), (
            f"count_bigrams(['ab']) should count .a, ab, b. once each:\n  expected\n{expected}\n  observed\n{out}\n"
            f"Row = current character, column = next character."
        )

    def test_tiny_list_table(self):
        out = fn("count_bigrams")(TINY, TINY_STOI)
        assert out.shape == (3, 3) and out.dtype == torch.int64, f"expected (3, 3) int64, observed {_fmt(out)}"
        assert int(out.sum()) == 15, (
            f"TINY has 15 bigrams (len(w) + 1 per word: 3+3+3+2+4), but the table sums to {int(out.sum())}. "
            f"Did you include both the start '.' and the end '.'?"
        )
        assert torch.equal(out, TINY_COUNTS), (
            f"count_bigrams(TINY):\n  expected\n{TINY_COUNTS}\n  observed\n{out}\n"
        )

    def test_uses_the_given_stoi(self):
        # Same words, but "a" and "b" swap ids: rows and columns 1 and 2 swap.
        out = fn("count_bigrams")(TINY, {".": 0, "b": 1, "a": 2})
        expected = TINY_COUNTS[[0, 2, 1]][:, [0, 2, 1]]
        assert torch.equal(out, expected), (
            f"with stoi {{'.': 0, 'b': 1, 'a': 2}} the table should be the TINY table with ids 1 and 2 swapped:\n"
            f"  expected\n{expected}\n  observed\n{out}\nLook ids up in the stoi argument."
        )

    def test_names_totals(self):
        words, stoi, _, counts, _ = _names_model()
        assert counts.shape == (27, 27) and counts.dtype == torch.int64, f"observed {_fmt(counts)}"
        # 32,033 names with 196,113 letters in total -> 196,113 + 32,033 = 228,146 bigrams
        assert int(counts.sum()) == 228_146, f"names.txt has 228,146 bigrams; your table sums to {int(counts.sum())}"
        assert int(counts[0].sum()) == 32_033 and int(counts[:, 0].sum()) == 32_033, (
            f"every name starts once and ends once, so row '.' and column '.' each sum to 32,033; "
            f"observed {int(counts[0].sum())} and {int(counts[:, 0].sum())}."
        )
        assert int(counts[0, 0]) == 0, "'..' never occurs (no empty names), but counts[0, 0] is nonzero"
        # Spot values from the makemore lecture's table (tests/fixtures/PROVENANCE.md).
        assert int(counts[stoi["n"], 0]) == 6763 and int(counts[stoi["a"], stoi["n"]]) == 5438, (
            f"expected counts['n', '.'] = 6763 (the most common bigram) and counts['a', 'n'] = 5438; "
            f"observed {int(counts[stoi['n'], 0])} and {int(counts[stoi['a'], stoi['n']])}"
        )


# ── Task 3: bigram_probs ──────────────────────────────────────────────────────


class TestBigramProbs:
    def test_tiny_smoothing_1(self):
        # rows of counts + 1: [1, 4, 3] / 8, [3, 2, 3] / 8, [4, 2, 2] / 8
        P = fn("bigram_probs")(TINY_COUNTS.clone(), smoothing=1)
        expected = torch.tensor([[1, 4, 3], [3, 2, 3], [4, 2, 2]], dtype=torch.float32) / 8
        assert P.shape == (3, 3), f"expected (3, 3), observed {_fmt(P)}"
        assert P.dtype == torch.float32, f"expected float32, observed {P.dtype}."
        assert torch.allclose(P, expected, atol=1e-6), (
            f"bigram_probs(TINY counts, smoothing=1):\n  expected\n{expected}\n  observed\n{P}\n"
        )

    def test_default_smoothing_is_1(self):
        P = fn("bigram_probs")(TINY_COUNTS.clone())
        assert torch.allclose(P[0], torch.tensor([1 / 8, 4 / 8, 3 / 8]), atol=1e-6), (
            f"bigram_probs(counts) without smoothing= should use smoothing=1; row 0 observed {P[0].tolist()}"
        )

    def test_tiny_smoothing_0_and_2(self):
        P0 = fn("bigram_probs")(TINY_COUNTS.clone(), smoothing=0)
        exp0 = torch.tensor([[0, 3, 2], [2, 1, 2], [3, 1, 1]], dtype=torch.float32) / 5
        assert torch.allclose(P0, exp0, atol=1e-6), f"smoothing=0:\n  expected\n{exp0}\n  observed\n{P0}"
        P2 = fn("bigram_probs")(TINY_COUNTS.clone(), smoothing=2)
        # counts + 2: [2, 5, 4], [4, 3, 4], [5, 3, 3]; every row total is 11
        exp2 = torch.tensor([[2, 5, 4], [4, 3, 4], [5, 3, 3]], dtype=torch.float32) / 11
        assert torch.allclose(P2, exp2, atol=1e-6), (
            f"smoothing=2 adds 2 to every count before normalizing:\n  expected\n{exp2}\n  observed\n{P2}\n"
            f""
        )

    def test_rows_sum_to_one_and_counts_untouched(self):
        _, _, _, counts, P = _names_model()
        before = counts.clone()
        P = fn("bigram_probs")(counts, smoothing=1)
        assert torch.equal(counts, before), "bigram_probs modified its counts argument in place; it must not"
        sums = P.sum(dim=1)
        assert torch.allclose(sums, torch.ones(27), atol=1e-5), (
            f"every row of P must sum to 1; observed row sums {sums.tolist()}. "
            f"Normalize each row by its own total."
        )
        assert (P > 0).all(), "with smoothing=1 every probability must be strictly positive"


# ── Task 4: nll ───────────────────────────────────────────────────────────────


class TestNLL:
    def test_tiny_by_hand_smoothing_1(self):
        # P (smoothing 1): row . = [1,4,3]/8, row a = [3,2,3]/8, row b = [4,2,2]/8.
        # The 15 bigrams and their probabilities:
        #   .a x3 -> 4/8   .b x2 -> 3/8   a. x2 -> 3/8   aa x1 -> 2/8   ab x2 -> 3/8
        #   b. x3 -> 4/8   ba x1 -> 2/8   bb x1 -> 2/8
        # -log(1/2) = 0.693147 (6 times) -> 4.158883
        # -log(3/8) = 0.980829 (6 times) -> 5.884976
        # -log(1/4) = 1.386294 (3 times) -> 4.158883
        # total 14.202742 ; mean = 14.202742 / 15 = 0.946849
        P = torch.tensor([[1, 4, 3], [3, 2, 3], [4, 2, 2]], dtype=torch.float32) / 8
        out = fn("nll")(TINY, P, TINY_STOI)
        assert isinstance(out, float), f"nll must return a Python float, observed {type(out).__name__}. Try .item()."
        assert abs(out - 0.946849) < 1e-6, (
            f"nll(TINY, P_smooth1): expected 0.946849 (= 14.202742 / 15 bigrams), observed {out:.6f}. "
            f"Sum of -log p over all 15 bigrams would be 14.202742."
        )
        oracle = F.cross_entropy(torch.log(P)[TINY_XS], TINY_YS).item()
        assert abs(out - oracle) < 1e-6, f"oracle F.cross_entropy(log P[xs], ys) = {oracle:.6f}, yours {out:.6f}"

    def test_tiny_by_hand_smoothing_0(self):
        # P (smoothing 0): row . = [0, .6, .4], row a = [.4, .2, .4], row b = [.6, .2, .2]
        # -log .6 = 0.510826 (x6: .a x3, b. x3) -> 3.064954
        # -log .4 = 0.916291 (x6: .b x2, a. x2, ab x2) -> 5.497744
        # -log .2 = 1.609438 (x3: aa, ba, bb) -> 4.828314
        # total 13.391012 ; mean 0.892734
        P = torch.tensor([[0, 3, 2], [2, 1, 2], [3, 1, 1]], dtype=torch.float32) / 5
        out = fn("nll")(TINY, P, TINY_STOI)
        assert abs(out - 0.892734) < 1e-6, f"nll(TINY, P_smooth0): expected 0.892734, observed {out:.6f}"

    def test_uniform_model_gives_log_V(self):
        P = torch.full((3, 3), 1 / 3)
        out = fn("nll")(TINY, P, TINY_STOI)
        assert abs(out - math.log(3)) < 1e-6, f"uniform P over V=3 must give log 3 = 1.098612, observed {out:.6f}"

    def test_names_counting_model(self):
        words, stoi, _, _, P = _names_model()
        out = fn("nll")(words, P, stoi)
        assert 2.45 <= out <= 2.50, (
            f"mean NLL of the smoothing-1 counting model on names.txt should be in [2.45, 2.50] "
            f"(makemore gets {NAMES_NLL_SMOOTH1}); observed {out:.6f}."
        )
        assert abs(out - NAMES_NLL_SMOOTH1) < 1e-3, f"expected {NAMES_NLL_SMOOTH1} +- 1e-3, observed {out:.6f}"

    def test_unseen_bigram_is_infinite_without_smoothing(self):
        words, stoi, _, counts, _ = _names_model()
        P0 = fn("bigram_probs")(counts, smoothing=0)
        out = fn("nll")(["andrejq"], P0, stoi)  # "jq" never occurs in names.txt
        assert math.isinf(out) and out > 0, (
            f"with smoothing=0, 'andrejq' contains the unseen bigram 'jq' (probability 0), so its NLL is +inf; "
            f"observed {out}."
        )
        P1 = fn("bigram_probs")(counts, smoothing=1)
        assert math.isfinite(fn("nll")(["andrejq"], P1, stoi)), "with smoothing=1 every NLL must be finite"


# ── Task 5: sample_word ───────────────────────────────────────────────────────


class TestSampleWord:
    itos = {0: ".", 1: "a", 2: "b"}

    def test_deterministic_chain(self):
        # . -> a -> b -> .   with probability 1 at every step
        P = torch.tensor([[0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [1.0, 0.0, 0.0]])
        out = fn("sample_word")(P, self.itos, torch.Generator().manual_seed(0))
        assert out == "ab", (
            f"P forces . -> a -> b -> . ; expected 'ab', observed {out!r}. Start at id 0, stop when 0 is drawn, "
            f"and leave the dots out."
        )

    def test_max_len_stops_a_loop(self):
        # . -> a, then a -> a forever: only max_len can stop it
        P = torch.tensor([[0.0, 1.0, 0.0], [0.0, 1.0, 0.0], [1.0, 0.0, 0.0]])
        out = fn("sample_word")(P, self.itos, torch.Generator().manual_seed(0), max_len=5)
        assert out == "aaaaa", f"with a -> a forever and max_len=5, expected 'aaaaa', observed {out!r}"
        out30 = fn("sample_word")(P, self.itos, torch.Generator().manual_seed(0))
        assert out30 == "a" * 30, f"default max_len is 30; observed a word of length {len(out30)}"

    def test_seeded_and_valid_on_names(self):
        _, _, itos, _, P = _names_model()
        g1 = torch.Generator().manual_seed(7)
        s1 = [fn("sample_word")(P, itos, g1) for _ in range(20)]
        g2 = torch.Generator().manual_seed(7)
        s2 = [fn("sample_word")(P, itos, g2) for _ in range(20)]
        assert s1 == s2, f"same seed must give the same words; observed\n  {s1[:5]}\n  {s2[:5]}"
        letters = set(string.ascii_lowercase)
        for w in s1:
            assert "." not in w, f"sampled word {w!r} contains '.'; dots mark start/end and are not returned"
            assert set(w) <= letters and len(w) <= 30, f"sampled word {w!r} has characters outside a-z or is too long"
        assert len(set(s1)) > 10, f"20 samples gave only {len(set(s1))} distinct words: {s1}; is the generator advancing?"

    def test_matches_makemore_samples(self):
        # Karpathy's makemore lecture: P = smoothing-1 bigram table of names.txt,
        # Generator seeded 2147483647, one multinomial draw per character.
        _, _, itos, _, P = _names_model()
        g = torch.Generator().manual_seed(2147483647)
        got = [fn("sample_word")(P, itos, g) for _ in range(5)]
        expected = ["cexze", "momasurailezitynn", "konimittain", "llayn", "ka"]
        assert got == expected, (
            f"five samples with seed 2147483647:\n  expected {expected}\n  observed {got}\n"
            f"Draw exactly one torch.multinomial(P[current], num_samples=1, replacement=True, generator=generator) "
            f"per character, starting from id 0."
        )


# ── Task 6: bigram_loss_and_grad ──────────────────────────────────────────────


class TestBigramLossAndGrad:
    def test_hand_example_uniform(self):
        # W = 0 -> every probs row is [1/3, 1/3, 1/3], loss = log 3 = 1.098612
        # dlogits = (probs - onehot(y)) / N with N = 3:
        #   ex 0 (x=0, y=1): [ 1/3, -2/3,  1/3] / 3
        #   ex 1 (x=0, y=2): [ 1/3,  1/3, -2/3] / 3
        #   ex 2 (x=2, y=2): [ 1/3,  1/3, -2/3] / 3
        # dW = xenc.T @ dlogits: row 0 = ex0 + ex1 = [2/9, -1/9, -1/9]; row 1 = 0 (x=1 never
        # occurs); row 2 = ex2 = [1/9, 1/9, -2/9]
        W = torch.zeros(3, 3)
        xs, ys = torch.tensor([0, 0, 2]), torch.tensor([1, 2, 2])
        loss, dW = fn("bigram_loss_and_grad")(W, xs, ys)
        assert loss.shape == () and loss.dtype == torch.float32, f"loss must be a 0-D float32 tensor, observed {_fmt(loss)}"
        assert dW.shape == (3, 3) and dW.dtype == torch.float32, f"dW must have W's shape and dtype (3, 3) float32, observed {_fmt(dW)}"
        assert abs(loss.item() - math.log(3)) < 1e-6, f"loss: expected log 3 = 1.098612, observed {loss.item():.6f}"
        expected = torch.tensor([[2 / 9, -1 / 9, -1 / 9], [0.0, 0.0, 0.0], [1 / 9, 1 / 9, -2 / 9]])
        assert torch.allclose(dW, expected, atol=1e-6), (
            f"dW for the uniform hand example:\n  expected\n{expected}\n  observed\n{dW}\n"
            f"Row 0 collects two examples, row 1 none. Check the 1/N and the sign."
        )

    def test_loss_matches_oracle(self):
        g = torch.Generator().manual_seed(11)
        W = torch.randn(5, 5, generator=g)
        xs, ys = torch.randint(0, 5, (12,), generator=g), torch.randint(0, 5, (12,), generator=g)
        loss, _ = fn("bigram_loss_and_grad")(W, xs, ys)
        oracle = F.cross_entropy(W[xs], ys)
        assert abs(loss.item() - oracle.item()) < 1e-6, (
            f"loss on random W (5, 5), N = 12: oracle F.cross_entropy = {oracle.item():.6f}, yours {loss.item():.6f}. "
            f""
        )

    @pytest.mark.parametrize("dtype,atol", [(torch.float32, 1e-6), (torch.float64, 1e-12)])
    def test_grad_matches_autograd(self, dtype, atol):
        g = torch.Generator().manual_seed(12)
        W = torch.randn(5, 5, generator=g).to(dtype)
        xs, ys = torch.randint(0, 5, (12,), generator=g), torch.randint(0, 5, (12,), generator=g)
        loss, dW = fn("bigram_loss_and_grad")(W.clone(), xs, ys)
        assert dW.dtype == dtype and loss.dtype == dtype, (
            f"with W of dtype {dtype}, loss and dW must have that dtype too; observed loss {loss.dtype}, dW {dW.dtype}. "
            f"Build the one-hot matrix in W's dtype."
        )
        Wr = W.clone().requires_grad_(True)
        F.cross_entropy(Wr[xs], ys).backward()
        diff = (dW - Wr.grad).abs().max().item()
        assert diff < atol, (
            f"dW differs from torch.autograd's gradient by {diff:.3e} (tolerance {atol:.0e}, {dtype}).\n"
            f"  autograd\n{Wr.grad}\n  yours\n{dW}\n"
            f"Common causes: missing / N, wrong sign, or forgetting rows that receive several examples. "
            f""
        )

    def test_large_logits_stay_finite(self):
        # exp(1000) overflows float32. The targets are chosen so no target probability is
        # astronomically small (that would need the log-sum-exp form, notebook §14).
        W = torch.tensor([[1000.0, 1001.0, 1002.0], [0.0, 0.0, 0.0], [-1000.0, 0.0, 1000.0]])
        xs, ys = torch.tensor([0, 2, 1]), torch.tensor([0, 2, 1])
        loss, dW = fn("bigram_loss_and_grad")(W, xs, ys)
        assert torch.isfinite(loss) and torch.isfinite(dW).all(), (
            f"logits near 1000 gave non-finite values: loss {loss.item()}, dW\n{dW}\n"
            f"Subtract each row's max before exp (notebook §11, Module 00)."
        )
        Wr = W.clone().requires_grad_(True)
        F.cross_entropy(Wr[xs], ys).backward()
        assert torch.allclose(dW, Wr.grad, atol=1e-6), f"dW with large logits disagrees with autograd:\n{dW}\nvs\n{Wr.grad}"

    def test_does_not_modify_W(self):
        g = torch.Generator().manual_seed(13)
        W = torch.randn(4, 4, generator=g)
        before = W.clone()
        fn("bigram_loss_and_grad")(W, torch.tensor([0, 1, 3]), torch.tensor([1, 2, 0]))
        assert torch.equal(W, before), "bigram_loss_and_grad changed W in place; it must only read W"

    def test_one_step_decreases_loss(self):
        g = torch.Generator().manual_seed(14)
        W = torch.randn(6, 6, generator=g)
        xs, ys = torch.randint(0, 6, (40,), generator=g), torch.randint(0, 6, (40,), generator=g)
        f = fn("bigram_loss_and_grad")
        loss0, dW = f(W, xs, ys)
        loss1, _ = f(W - 1.0 * dW, xs, ys)
        assert loss1.item() < loss0.item(), (
            f"one gradient-descent step W <- W - 1.0 * dW should lower the loss; observed {loss0.item():.6f} -> "
            f"{loss1.item():.6f}. If it went up, the sign of dW is flipped."
        )


# ── Task 7: training by gradient descent ──────────────────────────────────────


class TestGradientDescent:
    def test_100_steps_reach_the_counting_model(self):
        xs, ys = _all_name_pairs()  # all 228,146 bigrams of names.txt
        assert xs.numel() == 228_146
        f = fn("bigram_loss_and_grad")
        W = torch.randn(27, 27, generator=torch.Generator().manual_seed(2147483647))
        t0 = time.perf_counter()
        losses = []
        for _ in range(100):
            loss, dW = f(W, xs, ys)
            losses.append(loss.item())
            W = W - 50.0 * dW  # learning rate 50, as in makemore
        final = f(W, xs, ys)[0].item()
        elapsed = time.perf_counter() - t0
        assert losses[0] > 3.5, f"step-0 loss with random W should be about 3.76 (observed {losses[0]:.4f})"
        assert final < losses[0], f"100 steps did not lower the loss: {losses[0]:.4f} -> {final:.4f}"
        assert abs(final - NAMES_NLL_SMOOTH1) < 0.05, (
            f"after 100 steps at lr 50 the loss should be within 0.05 of the counting model's {NAMES_NLL_SMOOTH1} "
            f"(reference run: 2.4727); observed {final:.4f}. Loss every 20 steps: "
            f"{[round(l, 4) for l in losses[::20]]}."
        )
        assert elapsed < 60, (
            f"100 steps took {elapsed:.1f} s (reference: about 2 s). Avoid Python loops over the "
            f"N = 228,146 examples inside bigram_loss_and_grad."
        )
