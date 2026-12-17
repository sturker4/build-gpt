"""Module 17 tests for mygpt/generate.py: sample_next_token and the sampling half of generate.

Where the expected values come from (details in tests/fixtures/PROVENANCE.md):
1. Hand arithmetic in comments: softmax of the 5-logit vector z = [2, 1, 0.5, 0, -1] at temperatures 0.5, 1
   and 2; the top-k and top-p kept sets on hand distributions (notebook §5-§7 show the same numbers).
2. torch.multinomial as the oracle for "which token does this seed pick": the contract fixes HOW the draw
   is made (one draw per row over all V entries, filtered entries exactly 0, rows in batch order, from the
   generator passed in; torch.multinomial(probs, 1, generator=generator) on (B, V) does exactly that, and so
   does a row-by-row loop on the same generator), so the test computes the probabilities it expects by hand and asks
   torch.multinomial, with an identically seeded generator, which tokens those probabilities give.
3. Stand-in models defined in this file: _RuleModel (Module 09's weightless rule model, hand-computed
   outputs) and _TinyLM (a 300-parameter causal model with dropout, seeded), so these tests need no other
   module.
4. Hugging Face transformers 5.19.0 GPT2LMHeadModel.generate(do_sample=True) on the real GPT-2 with a seeded
   RNG (tests/fixtures/m17_hf_sampling.json), checked by TestRealGPT2Sampling (marker `network`; needs the
   548 MB weights already cached by Module 09; skipped otherwise, never downloads).

Learner names are fetched inside each test, so a name you have not written yet fails with "not written yet".
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from mygpt_support.testing import learner_attr

GEN = "mygpt.generate"
FIX = Path(__file__).parent / "fixtures"

Z = torch.tensor([2.0, 1.0, 0.5, 0.0, -1.0])  # the notebook's 5-logit vector


def snt():
    return learner_attr(GEN, "sample_next_token", "M17")


def gen():
    return learner_attr(GEN, "generate", "M17")


def rows(vec, n):
    """n identical rows of a 1-D logits vector: one call samples n times."""
    return vec.unsqueeze(0).repeat(n, 1)


def oracle(probs, seed):
    """Which tokens these probabilities give for this seed under the contract's draw rule."""
    return torch.multinomial(probs, num_samples=1, generator=torch.Generator().manual_seed(seed))


def freqs(tokens, V):
    return torch.bincount(tokens.view(-1), minlength=V).float() / tokens.numel()


def fmt(t):
    return "[" + ", ".join(f"{v:.3f}" for v in t.tolist()) + "]"


def assert_logits_not_modified(temperature, top_k, top_p, task):
    logits = rows(Z, 4)
    keep = logits.clone()
    snt()(logits, temperature, top_k, top_p, torch.Generator().manual_seed(0))
    assert torch.equal(logits, keep), (
        f"sample_next_token(logits, temperature={temperature}, top_k={top_k}, top_p={top_p}) changed the caller's "
        f"logits tensor (row 0 is now {logits[0].tolist()}, was {keep[0].tolist()}). Build new tensors; in-place ops "
        f"such as masked_fill_ or /= on the argument are not allowed, and at temperature 1 dividing may hand back "
        f"the argument itself."
    )


def call(logits, temperature=1.0, top_k=None, top_p=None, seed=0):
    out = snt()(logits, temperature, top_k, top_p, torch.Generator().manual_seed(seed))
    assert torch.is_tensor(out) and out.shape == (logits.shape[0], 1) and out.dtype == torch.long, (
        f"sample_next_token must return a (B, 1) int64 tensor; for logits {tuple(logits.shape)} observed "
        f"{tuple(out.shape) if torch.is_tensor(out) else type(out)} {getattr(out, 'dtype', '')}."
    )
    return out


# ======================================================================================
class TestSampleFromLogits:
    """Task 1: temperature 1, no filters: softmax, then one draw per row with the generator."""

    def test_shape_dtype_and_range(self):
        logits = torch.randn(4, 7)
        out = call(logits)
        assert out.min() >= 0 and out.max() < 7, f"token ids must be in 0..6; observed {out.view(-1).tolist()}"

    def test_frequencies_follow_softmax(self):
        out = call(rows(Z, 20000), seed=0)
        got, want = freqs(out, 5), torch.softmax(Z, -1)  # [0.563, 0.207, 0.126, 0.076, 0.028]
        assert torch.allclose(got, want, atol=0.02), (
            f"over 20,000 draws from z = {Z.tolist()} the token frequencies are {fmt(got)}; softmax(z) = {fmt(want)}. "
            f"[1, 0, 0, 0, 0] means argmax instead of a draw; [0.2]*5 means uniform (probabilities not used). "
            f""
        )

    def test_draw_matches_multinomial_on_the_probabilities(self):
        out = call(rows(Z, 2000), seed=3)
        want = oracle(rows(torch.softmax(Z, -1), 2000), seed=3)
        bad = (out != want).sum().item()
        assert bad == 0, (
            f"{bad} of 2,000 tokens differ from torch.multinomial(softmax(logits), 1, generator=<same seed>). The "
            f"contract fixes the draw: one token per row over all V entries in their original order, rows in batch "
            f"order, using generator=generator. That is what makes a seed reproduce the same text (Hugging Face's "
            f"sampler draws the same way)."
        )

    def test_rows_are_independent_distributions(self):
        logits = torch.full((3, 6), -30.0)
        logits[0, 4] = logits[1, 0] = logits[2, 5] = 30.0  # each row puts all its mass on one id
        out = call(logits)
        assert out.view(-1).tolist() == [4, 0, 5], (
            f"rows peaked at ids [4, 0, 5] gave {out.view(-1).tolist()}: each row is its own distribution "
            f"(softmax over the LAST dim, dim=-1)."
        )

    def test_same_seed_same_tokens_other_seed_differs(self):
        a, b = call(rows(Z, 50), seed=11), call(rows(Z, 50), seed=11)
        c = call(rows(Z, 50), seed=12)
        assert torch.equal(a, b), f"same seed, different tokens: pass generator= to torch.multinomial."
        assert not torch.equal(a, c), "seeds 11 and 12 gave the same 50 tokens: the generator seems unused"

    def test_generator_advances_between_calls(self):
        g = torch.Generator().manual_seed(5)
        a = snt()(rows(Z, 50), 1.0, None, None, g)
        b = snt()(rows(Z, 50), 1.0, None, None, g)
        assert not torch.equal(a, b), (
            "two calls with the SAME generator object gave the same 50 tokens: do not re-seed or copy the generator "
            "inside the function; each call must continue its random stream"
        )

    def test_generator_none_uses_the_global_rng(self):
        torch.manual_seed(21)
        a = snt()(rows(Z, 50), 1.0, None, None, None)
        torch.manual_seed(21)
        b = snt()(rows(Z, 50), 1.0, None, None, None)
        assert a.shape == (50, 1) and torch.equal(a, b), "generator=None must draw from torch's global RNG (torch.manual_seed)"


# ======================================================================================
class TestTemperature:
    """Task 2: divide the logits by the temperature; 0 means greedy; negative is an error."""

    @pytest.mark.parametrize("T", [0.5, 2.0])
    def test_frequencies_follow_softmax_of_z_over_T(self, T):
        out = call(rows(Z, 20000), temperature=T, seed=1)
        got, want = freqs(out, 5), torch.softmax(Z / T, -1)
        # T = 0.5: [0.829, 0.112, 0.041, 0.015, 0.002];  T = 2: [0.375, 0.227, 0.177, 0.138, 0.084]
        mult = torch.softmax(Z * T, -1)
        hint = " (that is softmax(z * T): multiplied instead of divided)" if torch.allclose(got, mult, atol=0.02) else ""
        assert torch.allclose(got, want, atol=0.02), (
            f"temperature {T}: token frequencies {fmt(got)}{hint}, expected softmax(z / {T}) = {fmt(want)}. "
            f"Below 1 sharpens, above 1 flattens."
        )

    def test_draw_matches_oracle(self):
        out = call(rows(Z, 2000), temperature=0.5, seed=4)
        want = oracle(rows(torch.softmax(Z / 0.5, -1), 2000), seed=4)
        assert (out != want).sum().item() == 0, (
            f"temperature 0.5: {(out != want).sum().item()} of 2,000 tokens differ from torch.multinomial(softmax(z / 0.5)) "
            f"with the same seed."
        )

    def test_temperature_zero_is_argmax_and_uses_no_randomness(self):
        logits = torch.tensor([[0.1, 2.5, -1.0, 2.4], [3.0, 3.0, 1.0, 0.0], [-5.0, -4.0, -3.0, -6.0]])
        g = torch.Generator().manual_seed(0)
        state = g.get_state().clone()
        sample = snt()  # fetched first: NotImplementedError ("not written yet") is a RuntimeError subclass
        try:
            out = sample(logits, 0.0, None, None, g)
        except NotImplementedError:
            raise
        except RuntimeError as err:
            pytest.fail(
                f"temperature 0 raised RuntimeError: {err}. Dividing by 0 gives inf/nan (notebook §5): check for 0 "
                f"BEFORE dividing and return the argmax per row.", pytrace=False)
        assert out.shape == (3, 1) and out.view(-1).tolist() == [1, 0, 2], (
            f"temperature 0 must be greedy: argmax per row, ties to the LOWER id (torch.argmax); expected [1, 0, 2], "
            f"observed {out.view(-1).tolist()}. Dividing by 0 gives inf/nan: handle 0 before dividing."
        )
        assert torch.equal(g.get_state(), state), "temperature 0 must not draw random numbers (the generator advanced)"

    def test_small_temperature_approaches_argmax(self):
        logits = torch.randn(64, 50, generator=torch.Generator().manual_seed(8))
        out = call(logits, temperature=1e-3, seed=0)
        assert torch.equal(out.view(-1), logits.argmax(-1)), (
            f"at temperature 0.001 every row should pick its argmax (the distribution is one-hot); "
            f"{(out.view(-1) != logits.argmax(-1)).sum().item()} of 64 rows did not."
        )

    def test_negative_temperature_raises(self):
        with pytest.raises(ValueError):
            snt()(rows(Z, 2), -0.5, None, None, torch.Generator().manual_seed(0))

    def test_logits_not_modified(self):
        assert_logits_not_modified(0.5, None, None, task=2)


# ======================================================================================
class TestTopK:
    """Task 3: keep the k largest logits per row (ties with the k-th kept), mask the rest to -inf."""

    def test_only_the_top_two_ever_appear_with_renormalized_frequencies(self):
        out = call(rows(Z, 20000), top_k=2, seed=2)
        got = freqs(out, 5)
        want = torch.tensor([0.7311, 0.2689, 0.0, 0.0, 0.0])  # e^2 / (e^2 + e^1), e^1 / (e^2 + e^1)
        assert got[2:].sum() == 0, (
            f"top_k=2 on z = {Z.tolist()}: tokens 2, 3, 4 must have probability exactly 0, but their frequencies are "
            f"{fmt(got[2:])}. Frequencies of ids 0..4: {fmt(got)}. If ids 3 and 4 dominate you kept the k SMALLEST "
            f"(torch.topk returns the largest by default)."
        )
        assert torch.allclose(got, want, atol=0.02), (
            f"top_k=2: frequencies {fmt(got)}, expected the two kept probabilities renormalized {fmt(want)}"
        )

    def test_draw_matches_oracle(self):
        out = call(rows(Z, 2000), top_k=3, seed=6)
        p = torch.softmax(Z, -1)
        p[3:] = 0.0  # the k = 3 largest logits are ids 0, 1, 2
        want = oracle(rows(p / p.sum(), 2000), seed=6)
        assert (out != want).sum().item() == 0, (
            f"top_k=3: {(out != want).sum().item()} of 2,000 tokens differ from torch.multinomial on the full "
            f"5-entry probabilities with ids 3, 4 set to 0 (same seed). Filtered entries must stay in the tensor with "
            f"probability 0 (mask the logits to -inf before the softmax), not be removed."
        )

    def test_rows_have_their_own_top_k(self):
        logits = torch.tensor([[5.0, 4.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 4.0, 5.0]])
        out = call(logits.repeat(500, 1), top_k=2, seed=0).view(500, 2)
        assert set(out[:, 0].tolist()) <= {0, 1} and set(out[:, 1].tolist()) <= {3, 4}, (
            f"row 0 must sample only ids {{0, 1}} and row 1 only {{3, 4}}; observed {sorted(set(out[:, 0].tolist()))} "
            f"and {sorted(set(out[:, 1].tolist()))}. The k-th largest value is per row (keep its dimension so it "
            f"broadcasts as a column)."
        )

    def test_top_k_one_is_argmax(self):
        logits = torch.randn(64, 50, generator=torch.Generator().manual_seed(9))
        out = call(logits, top_k=1, seed=0)
        assert torch.equal(out.view(-1), logits.argmax(-1)), "top_k=1 must always pick the row's argmax"

    def test_ties_with_the_kth_value_are_kept(self):
        out = call(rows(torch.tensor([2.0, 2.0, 1.0, 0.0]), 2000), top_k=1, seed=0)
        seen = sorted(set(out.view(-1).tolist()))
        assert seen == [0, 1], (
            f"logits [2, 2, 1, 0] with top_k=1: the rule removes entries STRICTLY smaller than the k-th largest value, "
            f"so both 2.0 entries stay (nanoGPT's rule); observed ids {seen}."
        )

    def test_k_at_least_vocab_changes_nothing(self):
        out = call(rows(Z, 2000), top_k=50, seed=7)
        want = oracle(rows(torch.softmax(Z, -1), 2000), seed=7)
        assert (out != want).sum().item() == 0, (
            "top_k=50 with only 5 entries must keep all 5 (use min(top_k, V)); the draw differs from the unfiltered one"
        )

    def test_top_k_below_one_raises(self):
        with pytest.raises(ValueError):
            snt()(rows(Z, 2), 1.0, 0, None, torch.Generator().manual_seed(0))

    def test_logits_not_modified_at_temperature_one(self):
        assert_logits_not_modified(1.0, 2, None, task=3)


# ======================================================================================
P_HAND = torch.tensor([0.10, 0.50, 0.05, 0.20, 0.15])  # ids 0..4; sorted: id1 .50, id3 .20, id4 .15, id0 .10, id2 .05
LOG_P = P_HAND.log()


def kept_probs(keep_ids):
    p = torch.zeros(5)
    p[keep_ids] = P_HAND[keep_ids]
    return p / p.sum()


class TestTopP:
    """Task 4: nucleus sampling with the inclusive rule: keep a token while the mass BEFORE it is < top_p."""

    @pytest.mark.parametrize("top_p,keep", [
        # mass before each sorted token: id1 0.00, id3 0.50, id4 0.70, id0 0.85, id2 0.95
        (0.6, [1, 3]),        # 0.50 < 0.6 keeps id3 (the token that crosses 0.6); 0.70 >= 0.6 drops id4
        (0.8, [1, 3, 4]),     # cutoff mid-distribution: id4 kept (0.70 < 0.8), id0 dropped (0.85 >= 0.8)
        (0.3, [1]),           # 0.50 >= 0.3: only the top token
        (0.01, [1]),          # the top token always survives (mass before it is 0)
    ])
    def test_kept_set_by_frequency_and_oracle(self, top_p, keep):
        out = call(rows(LOG_P, 4000), top_p=top_p, seed=5)
        seen = sorted(set(out.view(-1).tolist()))
        excl = {0.6: [1], 0.8: [1, 3], 0.3: [1], 0.01: [1]}[top_p]
        hint = (" (that is the EXCLUSIVE rule: you dropped the token that crosses top_p)"
                if seen == sorted(excl) and excl != keep else "")
        assert seen == sorted(keep), (
            f"probabilities {P_HAND.tolist()} (ids 0..4), top_p={top_p}: expected kept ids {sorted(keep)}, observed "
            f"{seen}{hint}. Sort descending; a token is kept while the mass of the tokens ranked BEFORE it is < "
            f"top_p. See notebook §7."
        )
        want = oracle(rows(kept_probs(keep), 4000), seed=5)
        assert (out != want).sum().item() == 0, (
            f"top_p={top_p}: the right ids appear, but {(out != want).sum().item()} of 4,000 draws differ from "
            f"torch.multinomial on the full 5-entry probabilities {fmt(kept_probs(keep))} (same seed). Map the "
            f"keep/drop decision back to the ORIGINAL id order before masking."
        )

    def test_rows_have_their_own_nucleus(self):
        b = torch.roll(LOG_P, 1)  # same probabilities moved one id to the right: 0.50 at id 2, 0.20 at id 4
        logits = torch.stack([LOG_P, b]).repeat(1000, 1)
        out = call(logits, top_p=0.6, seed=0).view(1000, 2)
        a_keep, b_keep = sorted(set(out[:, 0].tolist())), sorted(set(out[:, 1].tolist()))
        assert a_keep == [1, 3] and b_keep == [2, 4], (
            f"top_p=0.6 on two rows with the same probabilities in different id positions: row 0 must keep ids [1, 3], "
            f"row 1 ids [2, 4]; observed {a_keep} and {b_keep}. Sort each row separately (dim=-1) and map back "
            f"per row."
        )

    def test_temperature_is_applied_before_top_p(self):
        # T = 2: p ** 0.5 renormalized: id1 .340, id3 .215, id4 .186, id0 .152, id2 .107; masses before: 0, .340, .555, .741
        out = call(rows(LOG_P, 4000), temperature=2.0, top_p=0.6, seed=3)
        seen = sorted(set(out.view(-1).tolist()))
        assert seen == [1, 3, 4], (
            f"temperature 2 then top_p 0.6 must keep ids [1, 3, 4] (mass before id4 is 0.555 < 0.6 after "
            f"flattening); observed {seen}. [1, 3] means top-p was applied to the UNscaled distribution. "
            f"Order: temperature, top-k, top-p."
        )

    def test_top_k_is_applied_before_top_p(self):
        # top_k=2 keeps ids 1, 3 -> renormalized .714, .286; top_p 0.6: mass before id3 is .714 >= .6 -> only id 1
        out = call(rows(LOG_P, 4000), top_k=2, top_p=0.6, seed=3)
        seen = sorted(set(out.view(-1).tolist()))
        assert seen == [1], (
            f"top_k=2 then top_p=0.6 must keep only id 1 (after top-k the distribution is [.714, .286], and the mass "
            f"before id 3 is .714 >= 0.6); observed {seen}. [1, 3] means top-p looked at the distribution BEFORE "
            f"top-k."
        )

    @pytest.mark.parametrize("bad", [0.0, 1.5, -0.1])
    def test_top_p_out_of_range_raises(self, bad):
        with pytest.raises(ValueError):
            snt()(rows(Z, 2), 1.0, None, bad, torch.Generator().manual_seed(0))

    @pytest.mark.parametrize("temperature,top_k,top_p", [(1.0, None, 0.8), (1.0, 2, 0.8), (0.5, 2, 0.8)])
    def test_logits_not_modified(self, temperature, top_k, top_p):
        assert_logits_not_modified(temperature, top_k, top_p, task=4)


# ======================================================================================
class _RuleModel(nn.Module):
    """Module 09's weightless stand-in. Next token at the last position = (first + last + length) % 10 of its
    context, as a one-hot logits row. Refuses contexts longer than block_size; records grad and train mode."""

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


class _TinyLM(nn.Module):
    """A tiny seeded causal model with dropout (about 300 parameters, vocabulary 11, block_size 6).

    Position t sees tokens 0..t through a running mean of embeddings, so its output depends on the whole
    (cropped) context. It refuses contexts longer than block_size, like a GPT.
    """

    def __init__(self, dropout=0.0, seed=0):
        super().__init__()
        g = torch.Generator().manual_seed(seed)
        self.config = type("Cfg", (), {"block_size": 6, "vocab_size": 11})()
        self.wte = nn.Parameter(torch.randn(11, 8, generator=g))
        self.wpe = nn.Parameter(0.5 * torch.randn(6, 8, generator=g))
        self.head = nn.Parameter(torch.randn(8, 11, generator=g))
        self.drop = nn.Dropout(dropout)

    def forward(self, idx, targets=None):
        B, T = idx.shape
        assert T <= self.config.block_size, f"context of {T} tokens > block_size {self.config.block_size}"
        h = self.wte[idx] + self.wpe[:T]
        h = h.cumsum(1) / torch.arange(1, T + 1).view(1, T, 1)
        return 1.5 * torch.tanh(self.drop(h)) @ self.head, None


PROMPT = torch.tensor([[3, 1, 4, 1, 5, 9], [2, 7, 1, 8, 2, 8]])  # Module 09's crop prompt (6 > block_size 4)


class _PaddedLogitModel(nn.Module):
    """Three meaningful IDs and two padding IDs with deliberately dominant logits."""
    def __init__(self):
        super().__init__()
        self.config = type('Cfg', (), {'block_size': 4, 'vocab_size': 5})()

    def forward(self, idx, targets=None):
        scores = torch.tensor([0., 1., 2., 100., 200.], device=idx.device)
        return scores.expand(*idx.shape, 5), None


def replay(model, prompt, n, seed, temperature=1.0, top_k=None, top_p=None):
    """The contract restated: each step, the learner's own sample_next_token on the cropped context's last logits."""
    sample, g, seq = snt(), torch.Generator().manual_seed(seed), prompt.clone()
    model.eval()
    with torch.no_grad():
        for _ in range(n):
            logits, _ = model(seq[:, -model.config.block_size:])
            seq = torch.cat((seq, sample(logits[:, -1, :], temperature, top_k, top_p, g)), dim=1)
    return seq


class TestGenerateSampling:
    """Task 5: generate draws each token with sample_next_token; the Module 09 greedy path is unchanged."""

    def test_default_call_is_still_module_09_greedy(self):
        out = gen()(_RuleModel(4).eval(), PROMPT, 4)
        assert out[:, 6:].tolist() == [[7, 2, 1, 4], [3, 5, 1, 3]], (
            f"generate(model, idx, 4) with every sampling argument at its default must stay Module 09's greedy "
            f"decoder (hand values [[7, 2, 1, 4], [3, 5, 1, 3]]); observed {out[:, 6:].tolist()}. Module 09's "
            f"tests and the pretrained greedy check rely on it."
        )

    @pytest.mark.parametrize('settings', [{}, {'temperature': 0.}], ids=['default-greedy', 'explicit-greedy'])
    def test_padded_vocabulary_is_excluded_from_greedy(self, settings):
        prompt = torch.zeros(4, 1, dtype=torch.long)
        out = gen()(_PaddedLogitModel(), prompt, 5, valid_vocab_size=3, **settings)
        assert out[:, 1:].eq(2).all(), (
            f'Only IDs 0,1,2 are meaningful; their best score is ID 2. Padding IDs 3,4 have larger logits '
            f'but must never be selected. Observed {out[:, 1:].tolist()}. A vocab limit does not switch '
            f'default decoding to sampling.'
        )

    @pytest.mark.parametrize('filters', [{}, {'top_k': 1}, {'top_k': 4, 'top_p': .9}],
                             ids=['unfiltered', 'top-k-one', 'top-k-and-p'])
    def test_padded_vocabulary_is_excluded_before_sampling_filters(self, filters):
        prompt = torch.zeros(64, 1, dtype=torch.long)
        out = gen()(_PaddedLogitModel(), prompt, 5, valid_vocab_size=3,
                    generator=torch.Generator().manual_seed(17), **filters)
        assert out[:, 1:].ge(0).all() and out[:, 1:].lt(3).all(), (
            f'Sampled padding IDs are undecodable: only IDs 0..2 are valid, observed '
            f'{sorted(set(out[:, 1:].flatten().tolist()))}. Suppress padding before filtering or selection. '
            f''
        )
        if filters.get('top_k') == 1:
            assert out[:, 1:].eq(2).all(), 'top-k=1 must select the best meaningful ID after excluding padding.'
        if not filters:
            observed = freqs(out[:, 1:].contiguous(), 3)
            expected = torch.tensor([0.09003, 0.24473, 0.66524])  # e^0,e^1,e^2 normalized
            assert torch.allclose(observed, expected, atol=.08), (
                f'Excluding padding must renormalize meaningful scores; it must not turn an invalid draw '
                f'into a valid ID afterward. Expected frequencies near {expected.tolist()}, observed '
                f'{observed.tolist()}.'
            )

    @pytest.mark.parametrize('bad', [0, -1, True, 3.0, 6], ids=['zero', 'negative', 'bool', 'float', 'too-large'])
    def test_invalid_vocabulary_limit_raises(self, bad):
        with pytest.raises(ValueError, match='valid_vocab_size'):
            gen()(_PaddedLogitModel(), torch.zeros(1, 1, dtype=torch.long), 1, valid_vocab_size=bad)

    def test_temperature_zero_is_greedy_whatever_else_is_passed(self):
        m = _TinyLM()
        g = torch.Generator().manual_seed(0)
        state = g.get_state().clone()
        a = gen()(m, PROMPT[:, :3], 8)
        b = gen()(m, PROMPT[:, :3], 8, temperature=0.0, top_k=3, generator=g)
        assert torch.equal(a, b), (
            f"temperature=0 must give the greedy tokens {a[:, 3:].tolist()}; observed {b[:, 3:].tolist()}."
        )
        assert torch.equal(g.get_state(), state), "temperature=0 must not draw from the generator"

    @pytest.mark.parametrize("kw", [dict(temperature=1.0), dict(temperature=0.7), dict(temperature=1.3, top_k=4),
                                    dict(top_p=0.8), dict(temperature=0.9, top_k=5, top_p=0.9)])
    def test_tokens_are_sample_next_token_on_each_cropped_context(self, kw):
        m = _TinyLM()
        prompt = torch.tensor([[3, 1, 4], [1, 5, 9], [2, 6, 5]])
        out = gen()(m, prompt, 9, generator=torch.Generator().manual_seed(17), **kw)  # 3 + 9 > block_size 6
        want = replay(m, prompt, 9, 17, **{k: v for k, v in kw.items()})
        assert tuple(out.shape) == (3, 12), f"expected (3, 12), observed {tuple(out.shape)}"
        assert torch.equal(out, want), (
            f"with {kw} and a generator seeded 17, generate gave {out[:, 3:].tolist()}, but calling your own "
            f"sample_next_token on each step's cropped last-position logits with the same generator gives "
            f"{want[:, 3:].tolist()}. Pass temperature, top_k, top_p and the generator through, and draw every "
            f"row at every step."
        )

    def test_sampling_differs_from_greedy_and_is_reproducible(self):
        m = _TinyLM()
        greedy = gen()(m, PROMPT[:, :3], 8)
        runs = [gen()(m, PROMPT[:, :3], 8, generator=torch.Generator().manual_seed(s)) for s in (0, 0, 1)]
        assert torch.equal(runs[0], runs[1]), f"same seed, different text: use the generator."
        assert not torch.equal(runs[0], runs[2]), "seeds 0 and 1 gave identical text: the generator is ignored"
        assert not torch.equal(runs[0], greedy), (
            "passing a generator (temperature 1) must switch generate to sampling; it returned the greedy text"
        )

    def test_any_sampling_argument_switches_to_sampling(self):
        m = _TinyLM()
        greedy = gen()(m, PROMPT[:, :3], 8)
        differs = False
        for s in range(5):
            torch.manual_seed(s)
            differs |= not torch.equal(gen()(m, PROMPT[:, :3], 8, temperature=1.5), greedy)
        assert differs, (
            "generate(..., temperature=1.5) without a generator returned the greedy text for 5 global seeds: a "
            "non-default temperature, top_k or top_p alone must switch to sampling (global RNG when generator is None)"
        )

    def test_eval_mode_during_sampling_and_mode_restored(self):
        m = _TinyLM(dropout=0.5).train()
        a = gen()(m, PROMPT[:, :3], 8, generator=torch.Generator().manual_seed(4))
        b = gen()(m, PROMPT[:, :3], 8, generator=torch.Generator().manual_seed(4))
        assert torch.equal(a, b), (
            f"dropout 0.5, model in train mode, same seed: two generate calls differ, so dropout was active while "
            f"sampling. Run the model in eval mode inside generate."
        )
        assert m.training, "the model was in train mode before generate; it must be back in train mode after"
        want = replay(_TinyLM(dropout=0.5), PROMPT[:, :3], 8, 4)
        assert torch.equal(a, want), "with dropout off (eval) the tokens must equal the step-by-step replay"

    def test_no_grad_and_crop_on_the_sampling_path(self):
        rule = _RuleModel(4).train()
        out = gen()(rule, PROMPT, 4, top_k=1, generator=torch.Generator().manual_seed(0))
        assert out[:, 6:].tolist() == [[7, 2, 1, 4], [3, 5, 1, 3]], (
            f"top_k=1 on the rule model must reproduce the greedy hand values [[7, 2, 1, 4], [3, 5, 1, 3]] (crop to "
            f"the last 4 tokens, last position); observed {out[:, 6:].tolist()}."
        )
        assert not any(c["grad_enabled"] for c in rule.calls), "gradient recording was on during sampling (@torch.no_grad())"
        assert not any(c["training"] for c in rule.calls) and rule.training, "eval during, train mode restored after"


# ======================================================================================
class TestStopToken:
    """Task 6: a row that emits stop_token is finished; its later positions are stop_token; stop when all are."""

    def test_finished_row_is_padded_other_row_continues(self):
        out = gen()(_RuleModel(4).eval(), PROMPT, 4, stop_token=2)
        # greedy rows without stopping: [7, 2, 1, 4] and [3, 5, 1, 3]; row 0 emits 2 at step 2, row 1 never does
        assert tuple(out.shape) == (2, 10) and out[:, 6:].tolist() == [[7, 2, 2, 2], [3, 5, 1, 3]], (
            f"stop_token=2: row 0 must end [7, 2] and then hold the stop token in every later position, row 1 must be "
            f"unaffected: expected [[7, 2, 2, 2], [3, 5, 1, 3]], observed {out[:, 6:].tolist()} (shape "
            f"{tuple(out.shape)}). See notebook §9."
        )

    def test_stops_early_when_every_row_has_stopped(self):
        out = gen()(_RuleModel(4).eval(), PROMPT, 8, stop_token=5)
        # row 0: 7, 2, 1, 4, then [7 2 1 4] -> 7+4+4 = 15 -> 5 at step 5;  row 1: 3, 5 at step 2, then padding
        assert out[:, 6:].tolist() == [[7, 2, 1, 4, 5], [3, 5, 5, 5, 5]], (
            f"stop_token=5, max_new_tokens=8: row 1 stops at step 2, row 0 at step 5, so generation ends after step 5 "
            f"with shape (2, 11): expected [[7, 2, 1, 4, 5], [3, 5, 5, 5, 5]], observed {out[:, 6:].tolist()} "
            f"(shape {tuple(out.shape)})."
        )

    def test_stop_token_never_emitted_runs_to_max_new_tokens(self):
        out = gen()(_RuleModel(4).eval(), PROMPT, 4, stop_token=6)
        assert out[:, 6:].tolist() == [[7, 2, 1, 4], [3, 5, 1, 3]], "a stop token that never appears must change nothing"

    def test_stop_token_in_the_prompt_does_not_count(self):
        out = gen()(_RuleModel(4).eval(), PROMPT, 4, stop_token=9)  # 9 is in row 0's prompt, never generated here
        assert tuple(out.shape) == (2, 10) and out[:, 6:].tolist() == [[7, 2, 1, 4], [3, 5, 1, 3]], (
            f"only GENERATED tokens finish a row; a stop token inside the prompt must not. Observed "
            f"{out[:, 6:].tolist()}."
        )

    def test_sampling_rows_that_continue_are_unchanged(self):
        m, sample_prompt = _TinyLM(), torch.tensor([[3, 1, 4], [1, 5, 9], [2, 6, 5]])
        for seed in range(200):  # find a seed where row 0's 3rd new token appears nowhere else in rows 1, 2
            free = gen()(m, sample_prompt, 8, temperature=1.2, generator=torch.Generator().manual_seed(seed))
            stop = free[0, 5].item()
            if stop not in free[0, 3:5].tolist() and stop not in free[1:, 3:].reshape(-1).tolist():
                break
        else:
            pytest.skip("no suitable seed found (should not happen)")
        out = gen()(m, sample_prompt, 8, temperature=1.2, generator=torch.Generator().manual_seed(seed), stop_token=stop)
        want = free.clone()
        want[0, 6:] = stop
        assert torch.equal(out, want), (
            f"seed {seed}, stop_token={stop}: without stopping the rows are {free[:, 3:].tolist()}. Row 0 emits {stop} "
            f"at its 3rd new token, so expected {want[:, 3:].tolist()}, observed {out[:, 3:].tolist()}. Keep sampling "
            f"EVERY row at every step (so the random numbers each row gets do not depend on which rows have stopped) "
            f"and overwrite the finished rows' new tokens with stop_token."
        )


# ======================================================================================
_PRE: dict = {}


def real_gpt2():
    from mygpt_support.assets import gpt2_weights_cached

    if gpt2_weights_cached() is None:
        pytest.skip("GPT-2 weights are not cached in ~/.cache/mygpt/gpt2/ (548 MB); see Module 09 notebook §2.")
    if "model" not in _PRE:
        try:
            GPT = learner_attr("mygpt.model.gpt", "GPT", "M09")
        except (ImportError, NotImplementedError):
            raise NotImplementedError("M17: Module 09 is a prerequisite (GPT.from_pretrained_gpt2).") from None
        _PRE["model"] = GPT.from_pretrained_gpt2().eval()
    return _PRE["model"]


@pytest.mark.network
class TestRealGPT2Sampling:
    """The real GPT-2 against Hugging Face generate(do_sample=True) with the same seed (fixture, provenance)."""

    GOLD = json.loads((FIX / "m17_hf_sampling.json").read_text(encoding="utf-8"))

    @pytest.mark.parametrize("i", [0, 1, 2])
    def test_same_tokens_as_hugging_face(self, i):
        generate = gen()
        case = self.GOLD["cases"][i]
        c = case["case"]
        ids = self.GOLD["prompt_ids"]
        out = generate(real_gpt2(), torch.tensor([ids] * c["num_samples"]), c["max_new_tokens"],
                       temperature=c["temperature"], top_k=c["top_k"], top_p=c["top_p"],
                       generator=torch.Generator().manual_seed(c["seed"]), stop_token=50256)
        new = out[:, len(ids):].tolist()
        assert new == case["new_ids"], (
            f"{c['name']}: Hugging Face's sampler, seeded {c['seed']}, writes {case['texts']}; your token ids "
            f"{new} differ from {case['new_ids']}. Same model, same seed, same rule: the difference is in the order "
            f"temperature -> top-k -> top-p, the inclusive top-p rule, or how the draw is made."
        )
