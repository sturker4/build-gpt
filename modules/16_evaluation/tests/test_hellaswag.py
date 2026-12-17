"""Module 16 tests for mygpt/eval/hellaswag.py: render_example (Tasks 3-4), score_completions (Task 5),
evaluate_hellaswag (Task 6) and the comparison with OpenAI's GPT-2 (Task 7).

Where the expected values come from (details in tests/fixtures/PROVENANCE.md):
1. Hand arithmetic in comments, with a toy one-id-per-character tokenizer and a "unigram" stand-in model whose
   next-token probabilities are powers of 1/2, so every loss is a whole number of ln 2 units.
2. build-nanogpt (commit 6104ab1) run privately: its render_example (hellaswag.py lines 73-110, tiktoken 0.14.0
   "gpt2") on the first 30 validation examples, and its scoring code (lines 137-153) on a fixed random-logits case
   and on Hugging Face transformers 5.19.0 GPT2LMHeadModel ("gpt2", fp32, CPU) for the first 100 examples:
   tests/fixtures/m16_hellaswag_golden.json. The 30 examples are tests/fixtures/hellaswag_val_first30.jsonl, the
   first 30 lines of mygpt_support.assets.get_hellaswag_val() byte for byte.
3. Invariants: logits at positions that do not predict an ending token cannot change the scores; the last context
   position's logits must; a perfect next-token predictor scores about 0.

TestReferenceGPT2 needs OpenAI's weights (Module 09, 548 MB, cached in ~/.cache/mygpt/gpt2/); without them those
tests are SKIPPED, not passed. Tests marked network download the HellaSwag validation set (Parquet 6.3 MB; reading it
needs pyarrow from the `data` extra): uv run --extra data pytest modules/16_evaluation -m network -q
"""

from __future__ import annotations

import importlib
import json
import math
from pathlib import Path

import pytest
import torch
import torch.nn as nn

from mygpt_support.assets import AssetDownloadError, gpt2_weights_cached
from mygpt_support.testing import learner_attr

MOD = "mygpt.eval.hellaswag"
FIX = Path(__file__).parent / "fixtures"
FIX_JSONL = FIX / "hellaswag_val_first30.jsonl"
GOLD = json.loads((FIX / "m16_hellaswag_golden.json").read_text(encoding="utf-8"))
EXAMPLES = [json.loads(s) for s in FIX_JSONL.read_text(encoding="utf-8").splitlines()]
LN2 = math.log(2)


def fn(name):
    return learner_attr(MOD, name, "M16")


# ── stand-ins ─────────────────────────────────────────────────────────────────────────


class ToyTokenizer:
    """One id per character. Records every text it was asked to encode."""

    def __init__(self, alphabet=" abcd"):
        self.stoi = {ch: i for i, ch in enumerate(alphabet)}
        self.calls = []

    def encode_ordinary(self, text):
        self.calls.append(text)
        return [self.stoi[ch] for ch in text]


class UnigramModel(nn.Module):
    """model(idx) -> (logits, None); the same next-token distribution at every position.

    With probabilities (1/2, 1/4, 1/8, 1/16, 1/16) for ids (0, 1, 2, 3, 4) = (" ", "a", "b", "c", "d") of the toy
    tokenizer, the loss of a token is 1, 2, 3, 4, 4 units of ln 2. Records mode, grad state and input per call.
    """

    def __init__(self, probs=(1 / 2, 1 / 4, 1 / 8, 1 / 16, 1 / 16)):
        super().__init__()
        self.register_buffer("logp", torch.log(torch.tensor(probs)))
        self.w = nn.Parameter(torch.zeros(()))
        self.calls = []

    def forward(self, idx, targets=None):
        self.calls.append({"training": self.training, "grad": torch.is_grad_enabled(), "idx": idx.clone()})
        N, T = idx.shape
        return self.logp.expand(N, T, -1) + self.w, None


def toy_example(ctx, endings, label):
    return {"ctx": ctx, "endings": endings, "label": label}


# Hand dataset for evaluate_hellaswag (costs in ln 2 units; " "=1, a=2, b=3, c=4, d=4; context costs never count):
#   endings E = ["c", "a a", "b", "aa"] -> " c" 1+4=5 (2 tokens, avg 2.5), " a a" 1+2+1+2=6 (4 tokens, avg 1.5),
#                                          " b" 1+3=4 (2, avg 2.0), " aa" 1+2+2=5 (3, avg 1.667)
#   smallest sum -> row 2; smallest avg -> row 1
#   endings F = ["a", "b", "c", "bb"] -> sums 3, 4, 5, 7; avgs 1.5, 2.0, 2.5, 2.333 -> both pick row 0
HAND = [
    toy_example("dd", ["c", "a a", "b", "aa"], 2),   # acc right (2), acc_norm wrong (1)
    toy_example("d", ["c", "a a", "b", "aa"], 1),    # acc wrong, acc_norm right
    toy_example("dad", ["c", "a a", "b", "aa"], 1),  # acc wrong, acc_norm right
    toy_example("d", ["a", "b", "c", "bb"], 0),      # both right
]
# -> acc = 2/4 = 0.5, acc_norm = 3/4 = 0.75; first two only: acc 1/2, acc_norm 1/2


def write_jsonl(path, examples):
    path.write_text("".join(json.dumps(e) + "\n" for e in examples), encoding="utf-8")
    return path


_TOK: dict = {}


def tiktoken_tok():
    if "skip" in _TOK:
        pytest.skip(_TOK["skip"])
    if "tok" not in _TOK:
        from mygpt_support.tiktoken_backend import TiktokenGPT2

        try:
            _TOK["tok"] = TiktokenGPT2()
        except AssetDownloadError as e:
            _TOK["skip"] = f"GPT-2 tokenizer assets not cached and not downloadable: {e}"
            pytest.skip(_TOK["skip"])
    return _TOK["tok"]


# --------------------------------------------------------------------------- Task 3
class TestRenderTokens:
    def test_toy_example(self):
        tokens, _mask, label = fn("render_example")(toy_example("ab", ["a", "bb", "b", "ab"], 3), ToyTokenizer(" ab"))
        # ids: " "=0, a=1, b=2. context "ab" -> [1, 2]; " a" -> [0, 1]; " bb" -> [0, 2, 2]; " b" -> [0, 2];
        # " ab" -> [0, 1, 2]. Longest row 2 + 3 = 5 tokens; shorter rows padded with 0.
        expected = torch.tensor([[1, 2, 0, 1, 0], [1, 2, 0, 2, 2], [1, 2, 0, 2, 0], [1, 2, 0, 1, 2]])
        assert isinstance(tokens, torch.Tensor) and tokens.dtype == torch.int64, (
            f"tokens must be an int64 tensor, observed {type(tokens).__name__} {getattr(tokens, 'dtype', '')}"
        )
        assert tokens.shape == (4, 5), f"expected tokens of shape (4, Tmax) = (4, 5), observed {tuple(tokens.shape)}"
        assert torch.equal(tokens, expected), (
            f"toy example: expected\n{expected}\nobserved\n{tokens}\nEach row is the context's ids, then ' ' + ending's "
            f"ids, then zeros."
        )
        assert label == 3 and isinstance(label, int), f"label must be the int 3, observed {label!r}"

    def test_context_and_endings_tokenized_separately(self):
        tok = ToyTokenizer(" ab")
        ex = toy_example("ab", ["a", "bb", "b", "ab"], 0)
        fn("render_example")(ex, tok)
        wanted = {"ab", " a", " bb", " b", " ab"}
        assert wanted <= set(tok.calls), (
            f"expected encode_ordinary to be called on the context 'ab' and on ' ' + each ending; observed calls "
            f"{tok.calls}."
        )
        joined = [c for c in tok.calls if c.startswith("ab") and len(c) > 2]  # e.g. "ab a": context + ending
        assert not joined, f"the context and an ending were tokenized together ({joined}); tokenize them separately"

    def test_label_is_int_from_string(self):
        # some copies of HellaSwag store the label as a string ("2"); the result must be an int either way
        _t, _m, label = fn("render_example")(toy_example("a", ["a", "b", "a", "b"], "2"), ToyTokenizer(" ab"))
        assert label == 2 and isinstance(label, int), f"label '2' must become the int 2, observed {label!r}"

    def test_matches_build_nanogpt_tokens(self):
        tok = tiktoken_tok()
        render = fn("render_example")
        for ex, gold in zip(EXAMPLES, GOLD["render"]):
            tokens, _mask, label = render(ex, tok)
            exp = torch.tensor(gold["tokens"])
            assert tokens.shape == exp.shape and torch.equal(tokens, exp), (
                f"HellaSwag example ind={ex['ind']}: tokens differ from build-nanogpt's render_example "
                f"(shape {tuple(tokens.shape)} vs {tuple(exp.shape)}).\n  first row yours: {tokens[0].tolist()}\n"
                f"  first row gold:  {exp[0].tolist()}\nA missing leading space before each ending changes the ids. "
                f""
            )
            assert label == gold["label"], f"ind={ex['ind']}: label {label!r}, expected {gold['label']}"


# --------------------------------------------------------------------------- Task 4
class TestRenderMask:
    def test_toy_example(self):
        tokens, mask, _label = fn("render_example")(toy_example("ab", ["a", "bb", "b", "ab"], 3), ToyTokenizer(" ab"))
        # context = positions 0, 1; ending tokens follow; padding positions are 0 too
        expected = torch.tensor([[0, 0, 1, 1, 0], [0, 0, 1, 1, 1], [0, 0, 1, 1, 0], [0, 0, 1, 1, 1]])
        assert mask.dtype == torch.int64 and mask.shape == tokens.shape, (
            f"mask must be int64 with the shape of tokens {tuple(tokens.shape)}; observed {mask.dtype} "
            f"{tuple(mask.shape)}"
        )
        assert torch.equal(mask, expected), (
            f"toy example: expected mask\n{expected}\nobserved\n{mask}\n1 exactly on ending tokens; 0 on context and "
            f"padding."
        )

    def test_matches_build_nanogpt_masks(self):
        tok = tiktoken_tok()
        render = fn("render_example")
        for ex, gold in zip(EXAMPLES, GOLD["render"]):
            _tokens, mask, _label = render(ex, tok)
            exp = torch.tensor(gold["mask"])
            n_ctx = gold["ctx_len"]
            assert mask.shape == exp.shape and torch.equal(mask, exp), (
                f"HellaSwag example ind={ex['ind']}: mask differs from build-nanogpt's. Context has {n_ctx} tokens, "
                f"endings {gold['ending_lens']} tokens; your mask row sums {mask.sum(1).tolist()}, first "
                f"{n_ctx} entries of row 0: {mask[0, :n_ctx].tolist()}."
            )


# --------------------------------------------------------------------------- Task 5

# Hand case: V = 4, the same probabilities (1/2, 1/4, 1/8, 1/8) at every position, so the loss of token 0, 1, 2, 3 is
# 1, 2, 3, 3 units of ln 2. Context = the first two tokens [2, 3] in every row.
HAND_TOKENS = torch.tensor([[2, 3, 0, 1, 0],    # ending [0, 1]     -> 1 + 2 = 3 units, 2 tokens, avg 1.5
                            [2, 3, 2, 2, 2],    # ending [2, 2, 2]  -> 9 units, 3 tokens, avg 3
                            [2, 3, 1, 0, 0],    # ending [1]        -> 2 units, 1 token, avg 2 (then padding)
                            [2, 3, 3, 3, 0]])   # ending [3, 3]     -> 6 units, 2 tokens, avg 3
HAND_MASK = torch.tensor([[0, 0, 1, 1, 0], [0, 0, 1, 1, 1], [0, 0, 1, 0, 0], [0, 0, 1, 1, 0]])
HAND_SUM = torch.tensor([3.0, 9.0, 2.0, 6.0]) * LN2
HAND_AVG = torch.tensor([1.5, 3.0, 2.0, 3.0]) * LN2


def hand_logits():
    return torch.log(torch.tensor([0.5, 0.25, 0.125, 0.125])).expand(4, 5, 4).clone()


class TestScoreCompletions:
    def test_hand_case(self):
        s, a = fn("score_completions")(hand_logits(), HAND_TOKENS, HAND_MASK)
        assert s.shape == (4,) and a.shape == (4,), f"expected (4,) and (4,), observed {tuple(s.shape)}, {tuple(a.shape)}"
        assert torch.allclose(s, HAND_SUM, atol=1e-5), (
            f"sum_loss: expected [3, 9, 2, 6] x ln 2 = {[round(v, 4) for v in HAND_SUM.tolist()]}, observed "
            f"{[round(v, 4) for v in s.tolist()]}. +3 ln 2 in a row means a context token was scored; extra ln 2s "
            f"only in rows 0, 2, 3 (the padded rows) mean padding was scored; smaller values in every row suggest "
            f"the mask was not shifted with the targets."
        )
        assert torch.allclose(a, HAND_AVG, atol=1e-5), (
            f"avg_loss: expected [1.5, 3, 2, 3] x ln 2 = {[round(v, 4) for v in HAND_AVG.tolist()]}, observed "
            f"{[round(v, 4) for v in a.tolist()]} (sum divided by the number of ending tokens)."
        )

    def test_perfect_predictor_scores_zero(self):
        # logits at position t put +20 on the token at t + 1: a model that always knows the next token.
        g = torch.Generator().manual_seed(5)
        tokens = torch.randint(0, 7, (4, 6), generator=g)
        mask = torch.tensor([[0, 0, 1, 1, 1, 1], [0, 0, 1, 1, 0, 0], [0, 0, 1, 0, 0, 0], [0, 0, 1, 1, 1, 0]])
        logits = torch.zeros(4, 6, 7)
        logits[:, :-1, :] = 20.0 * nn.functional.one_hot(tokens[:, 1:], 7).float()
        s, _a = fn("score_completions")(logits, tokens, mask)
        # each kept loss is ln(1 + 6 e^-20) ~ 1.2e-8
        assert torch.all(s.abs() < 1e-3), (
            f"a model whose logits at t pick tokens[t + 1] must score ~0, observed sum_loss {s.tolist()}. Large values "
            f"mean the logits and the targets are not aligned: row t of logits predicts tokens[t + 1]."
            f""
        )

    def test_only_positions_predicting_ending_tokens_matter(self):
        g = torch.Generator().manual_seed(7)
        logits = torch.randn(4, 5, 4, generator=g)
        s0, a0 = fn("score_completions")(logits, HAND_TOKENS, HAND_MASK)
        # positions t whose NEXT token is not an ending token (and the last position, which predicts nothing)
        irrelevant = torch.ones(4, 5, dtype=torch.bool)
        irrelevant[:, :-1] = HAND_MASK[:, 1:] == 0
        noisy = logits.clone()
        noisy[irrelevant] += 50.0 * torch.randn(int(irrelevant.sum()), 4, generator=g)
        s1, a1 = fn("score_completions")(noisy, HAND_TOKENS, HAND_MASK)
        assert torch.allclose(s0, s1, atol=1e-5) and torch.allclose(a0, a1, atol=1e-5), (
            "changing the logits at positions that predict context or padding tokens changed the scores "
            f"({s0.tolist()} -> {s1.tolist()}). Only positions t with mask[t + 1] == 1 may count."
            ""
        )
        last_ctx = logits.clone()
        last_ctx[:, 1, :] += 5.0 * torch.randn(4, 4, generator=g)  # position 1 = last context token predicts token 2
        s2, _ = fn("score_completions")(last_ctx, HAND_TOKENS, HAND_MASK)
        assert not torch.allclose(s0, s2, atol=1e-4), (
            "the logits at the LAST CONTEXT position predict the first ending token, so they must change the score; "
            "yours did not react. The mask has to be shifted together with the tokens."
        )

    def test_matches_build_nanogpt_scoring(self):
        case = GOLD["score_case"]
        s, a = fn("score_completions")(torch.tensor(case["logits"]), torch.tensor(case["tokens"]),
                                       torch.tensor(case["mask"]))
        es, ea = torch.tensor(case["sum_loss"]), torch.tensor(case["avg_loss"])
        assert torch.allclose(s, es, atol=1e-4) and torch.allclose(a, ea, atol=1e-4), (
            f"fixed random case (4 rows, T=9, V=11): build-nanogpt's scoring gives sum {case['sum_loss']}, avg "
            f"{case['avg_loss']}; yours sum {[round(v, 6) for v in s.tolist()]}, avg {[round(v, 6) for v in a.tolist()]}."
        )

    def test_sum_is_avg_times_length(self):
        g = torch.Generator().manual_seed(3)
        logits = torch.randn(4, 5, 4, generator=g)
        s, a = fn("score_completions")(logits, HAND_TOKENS, HAND_MASK)
        n = torch.tensor([2.0, 3.0, 1.0, 2.0])
        assert torch.allclose(s, a * n, atol=1e-5), (
            f"sum_loss must equal avg_loss x (number of ending tokens = {n.tolist()}); observed sum {s.tolist()}, "
            f"avg {a.tolist()}. Did both come out as means?"
        )

    def test_half_precision_logits(self):
        s32, _ = fn("score_completions")(hand_logits(), HAND_TOKENS, HAND_MASK)
        s16, a16 = fn("score_completions")(hand_logits().to(torch.bfloat16), HAND_TOKENS, HAND_MASK)
        assert s16.dtype == torch.float32 and a16.dtype == torch.float32, (
            f"bf16 logits: the scores must come back as float32, observed {s16.dtype}, {a16.dtype}"
        )
        assert torch.allclose(s16, s32, atol=0.05), f"bf16 vs fp32 scores differ too much: {s16.tolist()} vs {s32.tolist()}"

    def test_bfloat16_cross_entropy_is_upcast(self):
        # Compare the SAME rounded inputs in two storage dtypes. Any difference here is
        # from doing the loss arithmetic in bf16, not from rounding the original logits.
        g = torch.Generator().manual_seed(1616)
        logits16 = (torch.randn(4, 24, 1024, generator=g) * 3).to(torch.bfloat16)
        tokens = torch.randint(0, 1024, (4, 24), generator=g)
        mask = torch.zeros(4, 24, dtype=torch.long)
        for row, end in enumerate((24, 19, 14, 9)):
            mask[row, 4:end] = 1
        score = fn("score_completions")
        expected = score(logits16.float(), tokens, mask)
        observed = score(logits16, tokens, mask)
        for name, got, wanted in zip(("sum_loss", "avg_loss"), observed, expected):
            assert got.dtype == torch.float32 and torch.allclose(got, wanted, atol=1e-4, rtol=0), (
                f"{name} from bf16 logits must match the SAME bf16-rounded values upcast to fp32 before "
                f"cross-entropy. Expected {wanted.tolist()}, observed {got.tolist()} ({got.dtype}). "
                f"Promoting the result after the loss does not recover lost precision."
            )


# --------------------------------------------------------------------------- Task 6
class TestEvaluateHellaswag:
    def test_hand_dataset(self, tmp_path):
        path = write_jsonl(tmp_path / "hand.jsonl", HAND)
        res = fn("evaluate_hellaswag")(UnigramModel(), ToyTokenizer(), "cpu", data_path=path)
        assert isinstance(res, dict) and set(res) >= {"acc", "acc_norm", "n"}, f"expected a dict with acc, acc_norm, n; got {res!r}"
        got = (res["acc"], res["acc_norm"], res["n"])
        assert res["n"] == 4 and abs(res["acc"] - 0.5) < 1e-9 and abs(res["acc_norm"] - 0.75) < 1e-9, (
            f"hand dataset (notebook §9 / test comments): expected (acc, acc_norm, n) = (0.5, 0.75, 4), observed {got}. "
            f"(0.75, 0.75) means acc used the average; (0.5, 0.0) means argmax instead of argmin or a shifted label. "
            f""
        )

    def test_limit(self, tmp_path):
        path = write_jsonl(tmp_path / "hand.jsonl", HAND)
        model = UnigramModel()
        res = fn("evaluate_hellaswag")(model, ToyTokenizer(), "cpu", limit=2, data_path=path)
        assert (res["acc"], res["acc_norm"], res["n"]) == (0.5, 0.5, 2), (
            f"limit=2 (first two hand examples): expected (0.5, 0.5, 2), observed {(res['acc'], res['acc_norm'], res['n'])}"
        )
        assert len(model.calls) == 2, f"limit=2 must run exactly 2 forward passes, observed {len(model.calls)}"
        with pytest.raises(ValueError):
            fn("evaluate_hellaswag")(model, ToyTokenizer(), "cpu", limit=0, data_path=path)

    def test_one_forward_per_example_on_rendered_tokens(self, tmp_path):
        path = write_jsonl(tmp_path / "hand.jsonl", HAND[:1])
        model = UnigramModel()
        fn("evaluate_hellaswag")(model, ToyTokenizer(), "cpu", data_path=path)
        # "dd" + " c" / " a a" / " b" / " aa": ids d=4, " "=0, a=1, b=2, c=3; longest row 2 + 4 = 6
        expected = torch.tensor([[4, 4, 0, 3, 0, 0], [4, 4, 0, 1, 0, 1], [4, 4, 0, 2, 0, 0], [4, 4, 0, 1, 1, 0]])
        assert len(model.calls) == 1 and torch.equal(model.calls[0]["idx"], expected), (
            f"expected one forward pass on the rendered (4, 6) tokens\n{expected}\nobserved "
            f"{[c['idx'].tolist() for c in model.calls]}"
        )

    def test_eval_mode_no_graph_and_mode_restored(self, tmp_path):
        path = write_jsonl(tmp_path / "hand.jsonl", HAND)
        model = UnigramModel().train()
        fn("evaluate_hellaswag")(model, ToyTokenizer(), "cpu", data_path=path)
        modes = {(c["training"], c["grad"]) for c in model.calls}
        assert modes == {(False, False)}, (
            f"every forward must run in eval mode without recording a graph; observed (training, grad) = {modes}. "
            f""
        )
        assert model.training, "the model was in train mode before evaluate_hellaswag and must be after it"

    @pytest.mark.parametrize("start_training", [True, False], ids=["train", "eval"])
    def test_mode_restored_after_an_error(self, tmp_path, start_training):
        evaluate = fn("evaluate_hellaswag")  # fetch first: missing work must stay NotImplementedError
        path = write_jsonl(tmp_path / "hand.jsonl", HAND[:1])

        class Broken(UnigramModel):
            def forward(self, idx, targets=None):
                raise RuntimeError("intentional evaluation failure")

        model = Broken().train(start_training)
        with pytest.raises(RuntimeError, match="intentional evaluation failure"):
            evaluate(model, ToyTokenizer(), "cpu", data_path=path)
        assert model.training is start_training, (
            f"evaluate_hellaswag must restore the starting mode even after an exception; started "
            f"training={start_training}, ended training={model.training}."
        )

    def test_default_data_comes_from_assets(self, tmp_path, monkeypatch):
        import mygpt_support.assets as assets

        path = write_jsonl(tmp_path / "hand.jsonl", HAND)
        called = []

        def fake_get(*a, **k):
            called.append(1)
            return path

        monkeypatch.setattr(assets, "get_hellaswag_val", fake_get)
        res = fn("evaluate_hellaswag")(UnigramModel(), ToyTokenizer(), "cpu")
        assert called and res["n"] == 4, (
            "with data_path=None the data must come from assets.get_hellaswag_val(), called at run time through the "
            "`assets` module (the skeleton's `from mygpt_support import assets`)."
        )


# --------------------------------------------------------------------------- Task 7

_GPT2: dict = {}


def _require(module_path, name, tag, dirname):
    try:
        importlib.import_module(module_path)
        return learner_attr(module_path, name, tag)
    except (ImportError, NotImplementedError):
        raise NotImplementedError(
            f"M16: Module {tag[1:]} is a prerequisite: this test needs your `{name}` from {module_path.replace('.', '/')}"
            f".py. Finish it first (uv run pytest modules/{dirname} -q)."
        ) from None


def pretrained_gpt2():
    if gpt2_weights_cached() is None:
        pytest.skip("GPT-2 weights are not cached in ~/.cache/mygpt/gpt2/ (548 MB). Download once with "
                    "`uv run pytest modules/09_gpt2_model -m network`, then re-run.")
    if "model" not in _GPT2:
        GPT = _require("mygpt.model.gpt", "GPT", "M09", "09_gpt2_model")
        _GPT2["model"] = GPT.from_pretrained_gpt2().eval()
    return _GPT2["model"]


class TestReferenceGPT2:
    def test_scores_match_hugging_face(self):
        render, score = fn("render_example"), fn("score_completions")
        model = pretrained_gpt2()
        tok = tiktoken_tok()
        with torch.no_grad():
            for ex, gold in zip(EXAMPLES[:5], GOLD["hf_gpt2"][:5]):
                tokens, mask, _label = render(ex, tok)
                logits, _ = model(tokens)
                s, a = score(logits, tokens, mask)
                es, ea = torch.tensor(gold["sum_loss"]), torch.tensor(gold["avg_loss"])
                assert torch.allclose(s, es, atol=5e-3) and torch.allclose(a, ea, atol=5e-3), (
                    f"example ind={ex['ind']}: Hugging Face GPT-2 + build-nanogpt scoring gives sum {gold['sum_loss']}, "
                    f"avg {gold['avg_loss']}; yours sum {[round(v, 4) for v in s.tolist()]}, avg "
                    f"{[round(v, 4) for v in a.tolist()]}."
                )

    def test_first_10_examples(self):
        evaluate = fn("evaluate_hellaswag")
        model = pretrained_gpt2()
        res = evaluate(model, tiktoken_tok(), "cpu", limit=10, data_path=FIX_JSONL)
        ref = GOLD["hf_summary"]["10"]  # acc 3/10, acc_norm 1/10
        got = (res["acc"], res["acc_norm"], res["n"])
        assert got == (ref["acc"], ref["acc_norm"], 10), (
            f"GPT-2 on the first 10 validation examples: Hugging Face + build-nanogpt give (acc, acc_norm, n) = "
            f"({ref['acc']}, {ref['acc_norm']}, 10); yours {got}."
        )

    @pytest.mark.network
    @pytest.mark.slow
    def test_first_100_examples_band(self):
        evaluate = fn("evaluate_hellaswag")
        model = pretrained_gpt2()
        Tok = _require("mygpt.tokenizer.gpt2", "GPT2Tokenizer", "M06", "06_gpt2_tokenizer")
        res = evaluate(model, Tok.from_pretrained(), "cpu", limit=100)
        # measured 2026-10-13: HF GPT-2 + build-nanogpt and the course reference both give acc 0.37, acc_norm 0.32
        # (smallest avg-loss margin between the best two endings over the 100 examples: 0.0071 nats)
        assert res["n"] == 100 and 0.30 <= res["acc_norm"] <= 0.34 and 0.35 <= res["acc"] <= 0.39, (
            f"GPT-2 on the first 100 validation examples: expected acc_norm 0.32 and acc 0.37 (+-0.02), observed {res}"
        )


@pytest.mark.network
def test_get_hellaswag_val_download_and_fixture():
    from mygpt_support.assets import HELLASWAG_VAL_N, get_hellaswag_val

    path = get_hellaswag_val()
    lines = path.read_text(encoding="utf-8").splitlines(keepends=True)
    assert len(lines) == HELLASWAG_VAL_N, f"expected {HELLASWAG_VAL_N} examples, found {len(lines)}"
    assert "".join(lines[:30]) == FIX_JSONL.read_text(encoding="utf-8"), "the fixture must be the file's first 30 lines"
    first = json.loads(lines[0])
    assert first["ind"] == 24 and first["label"] == 3 and len(first["endings"]) == 4
