"""Module 16 tests for mygpt/eval/loss.py: evaluate_loss (Task 1) and perplexity (Task 2).

Where the expected values come from:
1. Stand-ins with hand-computed answers. `_MeanModel` is a weightless "model" whose loss is the mean of the input
   batch x (plus 100 in training mode, like dropout changing the answer), and which records, per call, its mode,
   whether a graph was being recorded, the autocast state, and what it received. `_ListLoader` hands out fixed batches
   whose x values are constant: 1, 2, 6, 10, so means of the first k batches are hand arithmetic. One variant returns
   its loss as bf16 under autocast, with batch means 2.5 + k/64 (exact in bf16), to check that the average is not
   taken in bf16 (expected 2.5703125; bf16 averaging gives 2.5625 or 2.578125).
2. A tiny random GPT (your Module 09 code, a prerequisite) for one property test: evaluation is deterministic with
   dropout 0.5, and an untrained model's loss is close to ln(vocab_size) = ln 64 = 4.1589.
3. Perplexity: exp of hand values (ln 4 -> 4, ln 50257 -> 50257, 0 -> 1).
Learner names are fetched inside each test, so a name you have not written yet fails with "not written yet".
"""

from __future__ import annotations

import importlib
import math

import pytest
import torch
import torch.nn as nn

from mygpt_support.testing import learner_attr

MOD = "mygpt.eval.loss"


def fn(name):
    return learner_attr(MOD, name, "M16")


def _require_gpt():
    try:
        importlib.import_module("mygpt.model.gpt")
        return learner_attr("mygpt.model.gpt", "GPT", "M09"), learner_attr("mygpt.model.gpt", "GPTConfig", "M09")
    except (ImportError, NotImplementedError):
        raise NotImplementedError(
            "M16: Module 09 is a prerequisite. This test builds a tiny GPT with your mygpt/model/gpt.py, which is "
            "not finished yet. Finish it first (uv run pytest modules/09_gpt2_model -q)."
        ) from None


class _MeanModel(nn.Module):
    """forward(x, y) -> (logits, loss) with loss = mean(x) (+100 in train mode). Records every call."""

    def __init__(self):
        super().__init__()
        self.w = nn.Parameter(torch.zeros(()))  # so the loss has a graph when one is being recorded
        self.calls = []

    def forward(self, x, y=None):
        self.calls.append({
            "training": self.training,
            "grad": torch.is_grad_enabled(),
            "autocast": torch.is_autocast_enabled("cpu"),
            "autocast_dtype": torch.get_autocast_dtype("cpu"),
            "x": x.clone(),
            "y": None if y is None else y.clone(),
        })
        loss = x.float().mean() + self.w
        if self.training:
            loss = loss + 100.0
        return torch.zeros(*x.shape, 3), loss


class _ListLoader:
    """reset() / next_batch() over fixed batches; counts calls. Batch k has x filled with VALUES[k], y = x + 1."""

    VALUES = (1, 2, 6, 10)

    def __init__(self, B=2, T=3):
        self.batches = [(torch.full((B, T), v, dtype=torch.long), torch.full((B, T), v + 1, dtype=torch.long))
                        for v in self.VALUES]
        self.pos = 0
        self.resets = 0
        self.next_calls = 0
        self.log = []

    def reset(self):
        self.pos = 0
        self.resets += 1
        self.log.append("reset")

    def next_batch(self):
        b = self.batches[self.pos % len(self.batches)]
        self.pos += 1
        self.next_calls += 1
        self.log.append("next")
        return b


def _run(model=None, loader=None, num_batches=3, autocast_dtype=None):
    model = model if model is not None else _MeanModel()
    loader = loader if loader is not None else _ListLoader()
    out = fn("evaluate_loss")(model, loader, num_batches, "cpu", autocast_dtype)
    return out, model, loader


# --------------------------------------------------------------------------- Task 1
class TestEvaluateLoss:
    def test_hand_example(self):
        out, model, loader = _run(num_batches=3)
        # batch means 1, 2, 6 -> (1 + 2 + 6) / 3 = 3.0
        assert isinstance(out, float), f"evaluate_loss must return a Python float, observed {type(out).__name__}"
        assert abs(out - 3.0) < 1e-6, (
            f"batches with mean x 1, 2, 6 and num_batches=3: expected 3.0, observed {out}. 103.0 means the model "
            f"was left in training mode; 4.75 means four batches were used."
        )

    def test_exactly_num_batches_and_reset_first(self):
        _out, model, loader = _run(num_batches=2)
        assert loader.next_calls == 2 and len(model.calls) == 2, (
            f"num_batches=2: expected 2 next_batch() calls and 2 forward passes, observed {loader.next_calls} and "
            f"{len(model.calls)}."
        )
        assert loader.log[0] == "reset" and loader.resets >= 1, (
            f"the loader must be reset BEFORE the first batch (observed call order {loader.log})."
        )

    def test_fixed_batches_every_call(self):
        loader = _ListLoader()
        loader.next_batch()  # someone used the loader before: without reset() the next batch would be the second
        loader.next_batch()
        f = fn("evaluate_loss")
        a = f(_MeanModel(), loader, 3, "cpu", None)
        b = f(_MeanModel(), loader, 3, "cpu", None)
        # with reset first, both calls see batches 1, 2, 6 -> 3.0; without, (6 + 10 + 1) / 3 = 5.667 then 4.333 ...
        assert abs(a - 3.0) < 1e-6 and abs(b - 3.0) < 1e-6, (
            f"two calls on a loader that had already been advanced: expected 3.0 and 3.0, observed {a:.4f} and "
            f"{b:.4f}. A held-out loss must use the SAME batches every time."
        )

    def test_targets_reach_the_model(self):
        _out, model, _loader = _run(num_batches=2)
        for c in model.calls:
            assert c["y"] is not None and torch.equal(c["y"], c["x"] + 1), (
                "the model must be called as model(x, y) with the loader's targets y (here y = x + 1)."
            )

    def test_eval_mode_and_no_graph(self):
        _out, model, _loader = _run(num_batches=2)
        modes = [(c["training"], c["grad"]) for c in model.calls]
        assert all(m == (False, False) for m in modes), (
            f"during evaluation every forward must run in eval mode with no graph recorded; observed "
            f"(training, grad_enabled) per call = {modes}."
        )

    @pytest.mark.parametrize("start_training", [True, False])
    def test_mode_restored(self, start_training):
        model = _MeanModel()
        model.train(start_training)
        _run(model=model, num_batches=1)
        assert model.training is start_training, (
            f"the model was in {'train' if start_training else 'eval'} mode before evaluate_loss and must be in the "
            f"same mode after it; observed training={model.training}."
        )

    def test_mode_restored_after_an_error(self):
        class Broken(_MeanModel):
            def forward(self, x, y=None):
                raise RuntimeError("boom")

        f = fn("evaluate_loss")  # fetched first: a missing name is a NotImplementedError, itself a RuntimeError
        model = Broken().train()
        with pytest.raises(RuntimeError, match="boom"):
            f(model, _ListLoader(), 1, "cpu", None)
        assert model.training, "after an exception inside evaluate_loss the model must be back in train mode"

    def test_autocast(self):
        _out, model, _l = _run(num_batches=1, autocast_dtype=torch.bfloat16)
        c = model.calls[0]
        assert c["autocast"] and c["autocast_dtype"] == torch.bfloat16, (
            f"autocast_dtype=torch.bfloat16 with device 'cpu': the forward must run inside "
            f"torch.autocast(device_type='cpu', dtype=torch.bfloat16); observed enabled={c['autocast']}, "
            f"dtype={c['autocast_dtype']}."
        )
        _out, model, _l = _run(num_batches=1, autocast_dtype=None)
        assert not model.calls[0]["autocast"], "autocast_dtype=None: the forward must NOT run under autocast"

    def test_bf16_losses_averaged_in_float32(self):
        # Under autocast this stand-in hands back its loss as a bf16 tensor (allowed by the contract). The 8 batch
        # means 2.5 + k/64 (k = 1..8) are exact in bf16; their exact mean is 2.5703125. Averaging the 8 losses AS bf16
        # tensors loses digits: torch.stack(...).mean() in bf16 gives 2.5625, a running bf16 total gives 2.578125
        # (bf16 numbers near 20 are 0.125 apart). Accumulating in float32 or Python floats gives 2.5703125 exactly.
        class Bf16Loss(_MeanModel):
            def forward(self, x, y=None):
                logits, loss = super().forward(x, y)
                return logits, (loss.to(torch.bfloat16) if torch.is_autocast_enabled("cpu") else loss)

        loader = _ListLoader()
        loader.batches = [(torch.full((2, 3), 2.5 + k / 64), torch.full((2, 3), 0, dtype=torch.long))
                          for k in range(1, 9)]
        model = Bf16Loss()
        out = fn("evaluate_loss")(model, loader, 8, "cpu", torch.bfloat16)
        assert all(c["autocast"] for c in model.calls), "autocast_dtype=torch.bfloat16: the forward must run under autocast"
        assert isinstance(out, float) and abs(out - 2.5703125) < 1e-4, (
            f"8 batches whose bf16 losses are 2.515625, 2.53125, ..., 2.625: expected the mean 2.5703125, observed "
            f"{out!r}. 2.5625 or 2.578125 means the losses were added or averaged as bf16 tensors; keep the running "
            f"total in float32 or Python floats."
        )

    def test_rejects_zero_batches(self):
        with pytest.raises(ValueError):
            _run(num_batches=0)

    def test_tiny_gpt_is_deterministic_and_near_ln_v(self):
        f = fn("evaluate_loss")
        GPT, GPTConfig = _require_gpt()
        torch.manual_seed(0)
        model = GPT(GPTConfig(block_size=16, vocab_size=64, n_layer=2, n_head=2, n_embd=32, dropout=0.5)).train()
        g = torch.Generator().manual_seed(1)
        loader = _ListLoader()
        loader.batches = [(x, torch.roll(x, -1, dims=1)) for x in
                          (torch.randint(0, 64, (4, 16), generator=g) for _ in range(5))]
        a = f(model, loader, 4, "cpu", None)
        b = f(model, loader, 4, "cpu", None)
        assert a == b, (
            f"two evaluations of the same model on the same loader differ ({a} vs {b}): with dropout 0.5 this means "
            f"train mode (or different batches)."
        )
        assert abs(a - math.log(64)) < 0.3, f"untrained tiny GPT: expected about ln 64 = 4.159, observed {a:.4f}"
        assert model.training, "train mode must be restored after evaluate_loss"


# --------------------------------------------------------------------------- Task 2
class TestPerplexity:
    @pytest.mark.parametrize("loss,expected", [(0.0, 1.0), (math.log(4), 4.0), (math.log(50257), 50257.0),
                                               (2.7778, 16.0836)])
    def test_hand_values(self, loss, expected):
        got = fn("perplexity")(loss)
        assert isinstance(got, float), f"perplexity must return a Python float, observed {type(got).__name__}"
        assert abs(got - expected) <= 1e-4 * max(1.0, expected), (
            f"perplexity({loss:.4f}): expected exp(loss) = {expected}, observed {got}. For ln 4, 2.61 (2 ** loss) or "
            f"2.0 (a log2-based formula) means base 2; the loss is in nats (natural log)."
        )

    def test_accepts_a_tensor(self):
        got = fn("perplexity")(torch.tensor(math.log(8)))
        assert isinstance(got, float) and abs(got - 8.0) < 1e-4, f"perplexity(tensor(ln 8)): expected 8.0, observed {got!r}"

    def test_uniform_model(self):
        # a model that spreads probability evenly over 10 tokens has loss ln 10 on any data -> perplexity 10
        model_loss = nn.functional.cross_entropy(torch.zeros(6, 10), torch.arange(6)).item()
        assert abs(fn("perplexity")(model_loss) - 10.0) < 1e-4, "a uniform model over 10 tokens has perplexity 10"
