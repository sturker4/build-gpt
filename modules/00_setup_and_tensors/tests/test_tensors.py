"""Module 00 tests for mygpt/foundations/tensors.py.

Every expected number below was computed by hand (the arithmetic is in the comments) and
then double-checked against torch.nn.functional (torch 2.14.0, CPU, float32). The
``torch.nn.functional`` imports here are ORACLES: they check your answers. You may not use
them inside mygpt/foundations/tensors.py — ``test_no_forbidden_primitives`` enforces that.

Failure messages tell you what was compared and what was observed; they never tell you
how to fix it.
"""

import inspect
import math

import pytest
import torch
import torch.nn.functional as F

import mygpt.foundations.tensors as tensors_module
from mygpt.foundations.tensors import CharVocab, cross_entropy, get_batch, one_hot, softmax



def _fmt(t: torch.Tensor) -> str:
    return f"shape={tuple(t.shape)} dtype={t.dtype}"


# ── Rule enforcement ──────────────────────────────────────────────────────────


def test_no_forbidden_primitives():
    """The whole point of M00 is to build these three yourself."""
    src = inspect.getsource(tensors_module)
    # Function forms, method forms (x.softmax(...)), module classes (nn.Softmax,
    # nn.CrossEntropyLoss), and any import of the functional submodule under any alias.
    forbidden = [
        "F.softmax", "torch.softmax", ".softmax(", ".log_softmax(", "torch.special",
        "F.cross_entropy", "CrossEntropyLoss", "nll_loss", "NLLLoss",
        "F.one_hot", "torch.one_hot",
        "Softmax(", "nn.Softmax", "functional",
    ]
    found = [s for s in forbidden if s in src]
    assert not found, (
        f"mygpt/foundations/tensors.py contains {found}. In Module 00 you implement "
        "softmax, one_hot and cross_entropy from basic tensor operations (exp, sum, max, "
        "log, indexing, arithmetic). PyTorch's ready-made versions (as functions, tensor "
        "methods, or nn classes) are only used as oracles in the tests. Remove the "
        "forbidden call(s) and see notebook §'Specification'."
    )


# ── Task 1: CharVocab ─────────────────────────────────────────────────────────


class TestCharVocab:
    def test_sorted_unique_characters(self):
        v = CharVocab("hello world")
        # distinct characters of "hello world": ' ', 'd', 'e', 'h', 'l', 'o', 'r', 'w'
        expected_chars = [" ", "d", "e", "h", "l", "o", "r", "w"]
        assert set(v.stoi.keys()) == set(expected_chars), (
            f"stoi keys should be exactly the distinct characters of the text.\n"
            f"  expected: {expected_chars}\n  observed: {sorted(v.stoi.keys())}\n"
            f""
        )
        assert v.stoi == {c: i for i, c in enumerate(expected_chars)}, (
            f"stoi should number the characters 0, 1, 2, ... in sorted order.\n"
            f"  expected: {dict(enumerate(expected_chars))} (inverted)\n  observed: {v.stoi}\n"
            f""
        )

    def test_itos_inverts_stoi(self):
        v = CharVocab("baab")
        assert v.stoi == {"a": 0, "b": 1}, f"stoi for 'baab' observed {v.stoi}, expected {{'a': 0, 'b': 1}}"
        assert v.itos == {0: "a", 1: "b"}, (
            f"itos should be the inverse of stoi. observed itos={v.itos}."
        )

    def test_encode(self):
        v = CharVocab("baab")
        out = v.encode("ab")
        assert isinstance(out, list), f"encode must return a Python list, observed {type(out).__name__}"
        assert out == [0, 1], f"encode('ab') with stoi {v.stoi}: expected [0, 1], observed {out}"

    def test_decode(self):
        v = CharVocab("baab")
        out = v.decode([1, 0])
        assert out == "ba", f"decode([1, 0]) with itos {v.itos}: expected 'ba', observed {out!r}"

    def test_round_trip_and_len(self):
        text = "The quick brown fox jumps over the lazy dog.\n"
        v = CharVocab(text)
        s = "quick fox."
        assert v.decode(v.encode(s)) == s, (
            f"decode(encode(s)) should give back s.\n  s       = {s!r}\n"
            f"  encode  = {v.encode(s)}\n  decoded = {v.decode(v.encode(s))!r}\n"
        )
        assert len(v) == len(set(text)), (
            f"len(vocab) should equal the number of distinct characters ({len(set(text))}), observed {len(v)}."
        )


# ── Task 2: one_hot ───────────────────────────────────────────────────────────


class TestOneHot:
    def test_hand_example(self):
        out = one_hot(torch.tensor([0, 2, 1]), num_classes=3)
        expected = torch.tensor([[1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, 1.0, 0.0]])
        assert out.shape == (3, 3), f"expected shape (3, 3), observed {_fmt(out)}."
        assert out.dtype == torch.float32, (
            f"expected dtype torch.float32, observed {out.dtype}."
        )
        assert torch.equal(out, expected), (
            f"one_hot([0, 2, 1], 3):\n  expected\n{expected}\n  observed\n{out}\n"
        )

    def test_more_classes_than_used(self):
        out = one_hot(torch.tensor([1, 1]), num_classes=5)
        assert out.shape == (2, 5), f"expected shape (2, 5), observed {_fmt(out)}"
        assert out.sum(dim=1).tolist() == [1.0, 1.0], f"each row should sum to 1, observed row sums {out.sum(dim=1).tolist()}"
        assert out[:, 1].tolist() == [1.0, 1.0], f"column 1 should be all ones, observed {out[:, 1].tolist()}"

    def test_matches_torch_oracle(self):
        g = torch.Generator().manual_seed(1)
        idx = torch.randint(0, 7, (20,), generator=g)
        out = one_hot(idx, 7)
        oracle = F.one_hot(idx, 7).to(torch.float32)
        assert out.shape == oracle.shape, f"expected {_fmt(oracle)}, observed {_fmt(out)}"
        assert torch.equal(out, oracle), (
            f"one_hot disagrees with torch.nn.functional.one_hot on 20 random ids in [0, 7).\n"
            f"  idx = {idx.tolist()}\n  first differing row: {int((out != oracle).any(dim=1).nonzero()[0])}\n"
            f""
        )


# ── Task 3: softmax ───────────────────────────────────────────────────────────


class TestSoftmax:
    def test_hand_example_1d(self):
        # e^1 = 2.718282, e^2 = 7.389056, e^3 = 20.085537 ; sum = 30.192875
        # 2.718282/30.192875 = 0.090031 ; 7.389056/30.192875 = 0.244728 ; 20.085537/30.192875 = 0.665241
        out = softmax(torch.tensor([1.0, 2.0, 3.0]), dim=0)
        expected = torch.tensor([0.090031, 0.244728, 0.665241])
        assert out.shape == (3,), f"expected shape (3,), observed {_fmt(out)}"
        assert torch.allclose(out, expected, atol=1e-5), (
            f"softmax([1, 2, 3]):\n  expected {expected.tolist()}\n  observed {out.tolist()}\n"
        )

    def test_2d_dim0_vs_dim_minus_1(self):
        x = torch.tensor([[1.0, 2.0, 3.0], [1.0, 0.0, -1.0]])
        # dim=0 normalizes each COLUMN (the two rows compete):
        #   col 0: [1, 1]   -> 0.5, 0.5
        #   col 1: [2, 0]   -> e^2/(e^2+1) = 0.880797, 0.119203
        #   col 2: [3, -1]  -> e^3/(e^3+e^-1) = 0.982014, 0.017986
        expected_dim0 = torch.tensor([[0.5, 0.880797, 0.982014], [0.5, 0.119203, 0.017986]])
        # dim=-1 normalizes each ROW:
        #   row 0: [1, 2, 3]   -> 0.090031, 0.244728, 0.665241  (as above)
        #   row 1: [1, 0, -1]  -> same numbers reversed: 0.665241, 0.244728, 0.090031
        expected_last = torch.tensor([[0.090031, 0.244728, 0.665241], [0.665241, 0.244728, 0.090031]])
        out0 = softmax(x, dim=0)
        out1 = softmax(x, dim=-1)
        assert out0.shape == x.shape and out1.shape == x.shape, (
            f"softmax must keep the input shape {tuple(x.shape)}; observed dim=0 -> {_fmt(out0)}, dim=-1 -> {_fmt(out1)}"
        )
        assert torch.allclose(out0, expected_dim0, atol=1e-5), (
            f"softmax(x, dim=0) should normalize each column.\n  expected\n{expected_dim0}\n  observed\n{out0}\n"
            f"  column sums observed: {out0.sum(dim=0).tolist()} (should be [1, 1, 1])\n"
        )
        assert torch.allclose(out1, expected_last, atol=1e-5), (
            f"softmax(x, dim=-1) should normalize each row.\n  expected\n{expected_last}\n  observed\n{out1}\n"
            f"  row sums observed: {out1.sum(dim=-1).tolist()} (should be [1, 1])\n"
        )

    def test_btc_last_dim_matches_oracle(self):
        g = torch.Generator().manual_seed(2)
        x = torch.randn(2, 3, 4, generator=g)  # (B, T, C) = (2, 3, 4)
        out = softmax(x, dim=-1)
        oracle = F.softmax(x, dim=-1)
        assert out.shape == (2, 3, 4), f"expected shape (2, 3, 4), observed {_fmt(out)}"
        assert torch.allclose(out, oracle, atol=1e-6), (
            f"softmax on a (B, T, C) = (2, 3, 4) tensor along dim=-1 disagrees with torch.nn.functional.softmax.\n"
            f"  max abs difference: {(out - oracle).abs().max().item():.3e}\n"
            f"  observed sums over last dim: {out.sum(dim=-1).flatten().tolist()}\n"
        )

    def test_large_inputs_stay_finite(self):
        # Mathematically identical to softmax([1, 2, 3]) because adding a constant
        # to every input leaves softmax unchanged. Naive exp(1002) overflows to inf.
        out = softmax(torch.tensor([1001.0, 1002.0, 1003.0]), dim=0)
        assert torch.isfinite(out).all(), (
            f"softmax([1001, 1002, 1003]) produced non-finite values: {out.tolist()}. "
            f"exp of a large number overflows float32. notebook §'Softmax' explains the fix;"
        )
        assert torch.allclose(out, torch.tensor([0.090031, 0.244728, 0.665241]), atol=1e-5), (
            f"softmax([1001, 1002, 1003]) should equal softmax([1, 2, 3]) = [0.090031, 0.244728, 0.665241]; observed {out.tolist()}"
        )


# ── Task 4: cross_entropy ─────────────────────────────────────────────────────


class TestCrossEntropy:
    def test_hand_example(self):
        # row 0: logits [1, 2, 3], target 2 -> p = e^3 / (e^1+e^2+e^3) = 20.085537/30.192875 = 0.665241
        #        -log(0.665241) = 0.407606
        # row 1: logits [0, 0, 0], target 0 -> p = 1/3 ; -log(1/3) = 1.098612
        # mean  = (0.407606 + 1.098612) / 2 = 0.753109
        logits = torch.tensor([[1.0, 2.0, 3.0], [0.0, 0.0, 0.0]])
        targets = torch.tensor([2, 0])
        out = cross_entropy(logits, targets)
        assert out.shape == (), f"cross_entropy must return a scalar (shape ()), observed {_fmt(out)}."
        assert out.dtype == torch.float32, f"expected dtype float32, observed {out.dtype}"
        assert abs(out.item() - 0.753109) < 1e-5, (
            f"cross_entropy on the 2x3 hand example: expected 0.753109, observed {out.item():.6f}. "
            f"Per-row values should be 0.407606 and 1.098612."
        )

    def test_uniform_logits_give_log_V(self):
        # If every class gets the same score, p(correct) = 1/V and the loss is log(V).
        V = 10
        out = cross_entropy(torch.zeros(4, V), torch.tensor([0, 3, 7, 9]))
        assert abs(out.item() - math.log(V)) < 1e-5, (
            f"all-zero logits over V={V} classes should give loss log({V}) = {math.log(V):.6f}, observed {out.item():.6f}"
        )

    def test_confident_correct_prediction_has_small_loss(self):
        logits = torch.tensor([[10.0, 0.0, 0.0]])
        out = cross_entropy(logits, torch.tensor([0]))
        assert out.item() < 1e-3, f"a very confident correct prediction should have loss near 0, observed {out.item():.6f}"

    def test_matches_torch_oracle(self):
        g = torch.Generator().manual_seed(3)
        logits = torch.randn(8, 5, generator=g)
        targets = torch.randint(0, 5, (8,), generator=g)
        out = cross_entropy(logits, targets)
        oracle = F.cross_entropy(logits, targets)
        assert torch.allclose(out, oracle, atol=1e-5), (
            f"cross_entropy on random (8, 5) logits disagrees with torch.nn.functional.cross_entropy: "
            f"expected {oracle.item():.6f}, observed {out.item():.6f}."
        )


# ── Task 5: get_batch ─────────────────────────────────────────────────────────


class TestGetBatch:
    tokens = torch.arange(100, 150)  # 50 tokens with values 100..149, so value - 100 == position

    def test_shapes_and_dtype(self):
        g = torch.Generator().manual_seed(0)
        x, y = get_batch(self.tokens, block_size=8, batch_size=4, generator=g)
        assert x.shape == (4, 8) and y.shape == (4, 8), (
            f"expected x and y of shape (B, T) = (4, 8); observed x {_fmt(x)}, y {_fmt(y)}."
        )
        assert x.dtype == torch.int64 and y.dtype == torch.int64, (
            f"expected dtype int64 for both; observed x {x.dtype}, y {y.dtype}."
        )

    def test_y_is_x_shifted_by_one(self):
        g = torch.Generator().manual_seed(0)
        x, y = get_batch(self.tokens, block_size=8, batch_size=4, generator=g)
        assert torch.equal(y[:, :-1], x[:, 1:]), (
            f"y should be x shifted one position to the right (y[:, :-1] == x[:, 1:]).\n  x =\n{x}\n  y =\n{y}\n"
        )
        assert torch.equal(y[:, -1], x[:, -1] + 1), (
            f"the last column of y should be the token after the last column of x.\n  x[:, -1] = {x[:, -1].tolist()}\n  y[:, -1] = {y[:, -1].tolist()}"
        )

    def test_rows_are_contiguous_slices(self):
        g = torch.Generator().manual_seed(5)
        x, y = get_batch(self.tokens, block_size=6, batch_size=10, generator=g)
        # tokens are 100..149 in order, so a contiguous slice increases by exactly 1 each step
        diffs = x[:, 1:] - x[:, :-1]
        assert torch.equal(diffs, torch.ones_like(diffs)), (
            f"each row of x must be a contiguous slice of tokens (consecutive values here).\n  x =\n{x}\n"
        )
        for b in range(10):
            start = int(x[b, 0]) - 100
            assert torch.equal(x[b], self.tokens[start : start + 6]), f"row {b} of x is not tokens[{start}:{start + 6}]: {x[b].tolist()}"
            assert torch.equal(y[b], self.tokens[start + 1 : start + 7]), f"row {b} of y is not tokens[{start + 1}:{start + 7}]: {y[b].tolist()}"

    def test_start_positions_stay_in_range(self):
        # With L = 50 tokens and T = 8, the largest legal start is L - T - 1 = 41
        # (a start of 42 would need tokens[50] for y, which does not exist).
        L, T = 50, 8
        seen = set()
        for seed in range(40):
            g = torch.Generator().manual_seed(seed)
            x, _ = get_batch(self.tokens, block_size=T, batch_size=16, generator=g)
            starts = x[:, 0] - 100
            assert starts.min() >= 0, f"a start position was negative: {starts.tolist()}"
            assert starts.max() <= L - T - 1, (
                f"a start position exceeded L - T - 1 = {L - T - 1}: observed starts {starts.tolist()} (seed {seed}). "
                f""
            )
            seen.update(starts.tolist())
        # 40 seeds x 16 rows = 640 draws over 42 legal starts: a correct sampler sees every
        # legal start (the chance of missing any one of them is about 1e-6).
        legal = set(range(0, L - T))
        missing = sorted(legal - seen)
        assert not missing, (
            f"over 40 seeds x 16 rows these legal start positions were never drawn: {missing}. "
            f"The legal range is 0..{L - T - 1} inclusive and every value must be reachable; "
            f"your sampling range is too small."
        )

    def test_deterministic_with_same_seed(self):
        g1 = torch.Generator().manual_seed(123)
        g2 = torch.Generator().manual_seed(123)
        x1, y1 = get_batch(self.tokens, 8, 4, g1)
        x2, y2 = get_batch(self.tokens, 8, 4, g2)
        assert torch.equal(x1, x2) and torch.equal(y1, y2), (
            f"two generators seeded with 123 must give identical batches.\n  x1 =\n{x1}\n  x2 =\n{x2}\n"
            f"Are you passing `generator=` to the random call?"
        )
        g3 = torch.Generator().manual_seed(124)
        x3, _ = get_batch(self.tokens, 8, 4, g3)
        assert not torch.equal(x1, x3), "a different seed (124) gave exactly the same batch as seed 123; randomness seems unused."

    def test_on_real_text_via_charvocab(self):
        from mygpt_support.data import load_tinyshakespeare

        text = load_tinyshakespeare()
        vocab = CharVocab(text)
        assert len(vocab) == 65, f"tiny Shakespeare has 65 distinct characters, CharVocab reports {len(vocab)}"
        tokens = torch.tensor(vocab.encode(text[:10_000]), dtype=torch.int64)
        g = torch.Generator().manual_seed(1337)
        x, y = get_batch(tokens, block_size=16, batch_size=4, generator=g)
        assert x.shape == (4, 16) and y.shape == (4, 16), f"observed x {_fmt(x)}, y {_fmt(y)}"
        assert torch.equal(y[:, :-1], x[:, 1:]), "shift property failed on real text"
        for b in range(4):
            xs, ys = vocab.decode(x[b].tolist()), vocab.decode(y[b].tolist())
            assert ys[:-1] == xs[1:], f"decoded row {b}: x={xs!r} y={ys!r} are not shifted by one character"
            assert xs in text[:10_000], f"decoded row {b} {xs!r} is not a substring of the source text"
