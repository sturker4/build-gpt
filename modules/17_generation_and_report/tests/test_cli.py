"""Module 17 tests for mygpt/cli/generate.py (the command-line sampler).

The CLI is called in-process as main([...flags...]) with stdout captured. The model is a tiny GPT (your
Module 09 class, vocabulary 50257 so your Module 06 tokenizer can decode it, 1 layer, n_embd 16) saved to
tmp_path in the Module 11/12 checkpoint format: a dict with "model" = state_dict and "config" =
asdict(TrainConfig), whose "model" entry holds the GPTConfig fields). `--ckpt gpt2` is checked by replacing
GPT.from_pretrained_gpt2 with a stand-in for the duration of the test (no download).

The tokenizer assets (encoder.json, vocab.bpe, 1.5 MB) come from Module 06's cache; if they are missing
and cannot be downloaded these tests are skipped. One test (marker `network`) runs the real GPT-2 and
compares with Hugging Face's sampler (tests/fixtures/m17_hf_sampling.json).
"""

from __future__ import annotations

import dataclasses
import importlib
import json
import subprocess
import sys
from pathlib import Path

import pytest
import torch

from mygpt_support.testing import learner_attr

CLI = "mygpt.cli.generate"
FIX = Path(__file__).parent / "fixtures"
REPO = Path(__file__).resolve().parents[3]
PROMPT = "Hello, I'm a language model,"

_PREREQS = [
    ("mygpt.model.attention", "CausalSelfAttention", "M07", "07_causal_attention"),
    ("mygpt.model.layers", "Block", "M08", "08_gpt2_layers"),
    ("mygpt.model.gpt", "GPT", "M09", "09_gpt2_model"),
    ("mygpt.tokenizer.gpt2", "GPT2Tokenizer", "M06", "06_gpt2_tokenizer"),
    ("mygpt.generate", "generate", "M09", "09_gpt2_model (and Tasks 5-6 here)"),
    ("mygpt.generate", "sample_next_token", "M17", "17_generation_and_report Tasks 1-4"),
]


def _prereq(module_path, name, tag, folder):
    try:
        return learner_attr(module_path, name, tag)
    except (NotImplementedError, ImportError):
        raise NotImplementedError(
            f"M17: `{name}` ({module_path.replace('.', '/')}.py) is a prerequisite of the CLI and is not usable yet. "
            f"Finish it first (uv run pytest modules/{folder.split()[0]} -q)."
        ) from None


def cli_main():
    for spec in _PREREQS:
        _prereq(*spec)
    return learner_attr(CLI, "main", "M17")


_TOK: dict = {}


def tokenizer():
    if "tok" not in _TOK:
        from mygpt_support.assets import get_gpt2_tokenizer_assets

        try:
            get_gpt2_tokenizer_assets()
        except Exception as e:  # offline and not cached
            pytest.skip(f"GPT-2 tokenizer assets are not cached and could not be downloaded: {e}")
        _TOK["tok"] = _prereq("mygpt.tokenizer.gpt2", "GPT2Tokenizer", "M06", "06_gpt2_tokenizer").from_pretrained()
    return _TOK["tok"]


def tiny_gpt(seed=0, vocab_size=50257):
    GPT = _prereq("mygpt.model.gpt", "GPT", "M09", "09_gpt2_model")
    GPTConfig = _prereq("mygpt.model.gpt", "GPTConfig", "M09", "09_gpt2_model")
    cfg = GPTConfig(block_size=16, vocab_size=vocab_size, n_layer=1, n_head=2, n_embd=16, dropout=0.0, bias=True)
    torch.manual_seed(seed)
    return GPT(cfg)


def save_ckpt(model, path):
    """Module 11/12 checkpoint layout; only "model" and "config"["model"] are needed for sampling."""
    torch.save({
        "model": model.state_dict(),
        "optimizer": {},
        "step": 7,
        "config": {"model": dataclasses.asdict(model.config), "seed": 1337, "B": 2, "T": 16},
        "loader_state": {"train": {"shard_index": 0, "position": 0}},
        "rng": {},
        "val_loss": None,
        "meta": {"note": "tiny test checkpoint"},
    }, path)
    return str(path)


def make_ckpt(tmp_path):
    """A tiny checkpoint in tmp_path (built inside each test, so a missing prerequisite is a test failure)."""
    tokenizer()
    return save_ckpt(tiny_gpt(), tmp_path / "tiny.pt")


def run(capsys, argv):
    main = cli_main()
    capsys.readouterr()
    ret = main(argv)
    out = capsys.readouterr().out
    return ret, out


def lines(out):
    return out.rstrip("\n").split("\n") if out.strip() else []


# ======================================================================================
class TestCLI:
    @pytest.mark.parametrize('temperature', ['0', '0.8'], ids=['greedy', 'sampled'])
    def test_padded_training_checkpoint_remains_decodable(self, capsys, tmp_path, temperature):
        tok = tokenizer()
        model = tiny_gpt(vocab_size=50304)
        meaningful_id = tok.encode_ordinary('x')[0]
        with torch.no_grad():
            model.transformer.ln_f.weight.zero_()
            model.transformer.ln_f.bias.fill_(1.)
            model.transformer.wte.weight.zero_()
            model.transformer.wte.weight[meaningful_id].fill_(1.)
            model.transformer.wte.weight[tok.n_vocab:].fill_(2.)  # higher logits for invalid IDs
        ckpt = save_ckpt(model, tmp_path / 'padded.pt')
        got, _ = run(capsys, ['--ckpt', ckpt, '--prompt', PROMPT, '--max-new-tokens', '3',
                             '--temperature', temperature, '--top-k', '1'])
        assert got == [PROMPT + 'xxx'], (
            f'A 50304-output training checkpoint must suppress IDs >= tokenizer.n_vocab ({tok.n_vocab}) '
            f'before greedy/sampled selection. Expected a decodable {PROMPT + "xxx"!r}, got {got!r}. '
            f''
        )

    @pytest.mark.parametrize('vocab_size', [50257, 50304], ids=['reference-sized', 'padded'])
    def test_vocabulary_limit_is_passed_only_for_padded_models(self, capsys, tmp_path, monkeypatch, vocab_size):
        tok = tokenizer()
        main = cli_main()
        seen = []

        def recorder(model, idx, max_new_tokens, **kwargs):
            seen.append(kwargs)
            return idx.clone()

        monkeypatch.setattr(importlib.import_module('mygpt.generate'), 'generate', recorder)
        ckpt = save_ckpt(tiny_gpt(vocab_size=vocab_size), tmp_path / 'size.pt')
        main(['--ckpt', ckpt, '--prompt', PROMPT, '--max-new-tokens', '0'])
        assert len(seen) == 1
        if vocab_size > tok.n_vocab:
            assert seen[0].get('valid_vocab_size') == tok.n_vocab, 'Pass the tokenizer size for padded outputs.'
        else:
            assert 'valid_vocab_size' not in seen[0], 'Unpadded/reference calls must omit the optional vocab keyword.'

    def test_help_lists_every_flag(self, capsys):
        main = cli_main()
        with pytest.raises(SystemExit) as e:
            main(["--help"])
        out = capsys.readouterr().out
        assert e.value.code == 0, "--help must exit with status 0 (argparse does this for you)"
        flags = ["--ckpt", "--prompt", "--max-new-tokens", "--temperature", "--top-k", "--top-p", "--seed",
                 "--num-samples"]
        missing = [f for f in flags if f not in out]
        assert not missing, f"--help does not mention {missing}; fixes these flag names."

    def test_num_samples_gives_that_many_lines_each_starting_with_the_prompt(self, capsys, tmp_path):
        ckpt = make_ckpt(tmp_path)
        ret, out = run(capsys, ["--ckpt", ckpt, "--prompt", PROMPT, "--max-new-tokens", "6", "--num-samples", "3"])
        ls = lines(out)
        assert len(ls) == 3, (
            f"--num-samples 3 must print exactly 3 lines to stdout (one per sample; other messages go to stderr); "
            f"observed {len(ls)}: {ls!r}."
        )
        assert all(line.startswith(PROMPT) for line in ls), f"each line must start with the prompt; observed {ls!r}"
        assert isinstance(ret, list) and len(ret) == 3 and all(isinstance(t, str) for t in ret), (
            f"main must return the list of the 3 decoded samples (str); observed {type(ret).__name__}"
        )

    def test_samples_differ_and_seed_reproduces(self, capsys, tmp_path):
        ckpt = make_ckpt(tmp_path)
        base = ["--ckpt", ckpt, "--prompt", PROMPT, "--max-new-tokens", "8", "--num-samples", "2"]
        _, a = run(capsys, base + ["--seed", "3"])
        _, b = run(capsys, base + ["--seed", "3"])
        _, c = run(capsys, base + ["--seed", "4"])
        assert a == b, f"--seed 3 twice gave different text:\n{a}\n{b}\nSeed a torch.Generator from --seed."
        assert a != c, "--seed 3 and --seed 4 gave the same text: --seed is not reaching the sampler"
        la = lines(a)
        assert len(la) == 2 and la[0] != la[1], (
            f"the two samples of one run are identical: {la!r}. With the default settings the CLI must SAMPLE "
            f"(pass the seeded generator to generate; with every sampling argument at its default generate is "
            f"greedy)."
        )

    def test_flags_reach_generate(self, capsys, tmp_path):
        ckpt = make_ckpt(tmp_path)
        tok = tokenizer()
        generate = learner_attr("mygpt.generate", "generate", "M17")
        model = tiny_gpt().eval()
        ids = tok.encode(PROMPT)
        out = generate(model, torch.tensor([ids] * 2), 5, temperature=0.7, top_k=20, top_p=0.9,
                       generator=torch.Generator().manual_seed(11), stop_token=tok.eot_token)
        want = []
        for row in out.tolist():
            new = row[len(ids):]
            new = new[: new.index(tok.eot_token)] if tok.eot_token in new else new
            want.append(tok.decode(ids + new))
        ret, printed = run(capsys, ["--ckpt", ckpt, "--prompt", PROMPT, "--max-new-tokens", "5", "--temperature", "0.7",
                                    "--top-k", "20", "--top-p", "0.9", "--seed", "11", "--num-samples", "2"])
        assert ret == want, (
            f"the CLI with --temperature 0.7 --top-k 20 --top-p 0.9 --seed 11 --num-samples 2 returned {ret!r}; "
            f"generate on the same model with those arguments and torch.Generator().manual_seed(11), prompt batched "
            f"twice, gives {want!r}. Check that every flag is passed through (types: int, float) and the checkpoint's "
            f"weights are loaded."
        )

    def test_checkpoint_weights_are_loaded(self, capsys, tmp_path):
        tok = tokenizer()
        generate = learner_attr("mygpt.generate", "generate", "M17")
        ids = tok.encode(PROMPT)
        args = ["--prompt", PROMPT, "--max-new-tokens", "6", "--temperature", "0"]
        for seed in (5, 6):
            model = tiny_gpt(seed=seed).eval()
            p = save_ckpt(model, tmp_path / f"seed{seed}.pt")
            new = generate(model, torch.tensor([ids]), 6)[0, len(ids):].tolist()
            new = new[: new.index(tok.eot_token)] if tok.eot_token in new else new
            want = tok.decode(ids + new)
            ret, _ = run(capsys, ["--ckpt", p] + args)
            assert ret == [want], (
                f"--temperature 0 on a checkpoint must give the greedy text of the model whose state dict is stored "
                f"under the checkpoint's 'model' key: expected {[want]!r}, observed {ret!r}. A freshly initialized "
                f"model (weights not loaded) gives different text."
            )

    def test_ckpt_gpt2_uses_from_pretrained(self, capsys, monkeypatch):
        tokenizer()
        cli_main()
        GPT = learner_attr("mygpt.model.gpt", "GPT", "M09")
        stand_in = tiny_gpt(seed=2)
        calls = []

        def fake(cls, weights_path=None):
            calls.append(weights_path)
            return stand_in

        monkeypatch.setattr(GPT, "from_pretrained_gpt2", classmethod(fake))
        ret, out = run(capsys, ["--ckpt", "gpt2", "--prompt", PROMPT, "--max-new-tokens", "4"])
        assert calls, f"--ckpt gpt2 must load OpenAI's weights with GPT.from_pretrained_gpt2()."
        assert len(lines(out)) == 1 and lines(out)[0].startswith(PROMPT)

    def test_stops_at_end_of_text(self, capsys, tmp_path):
        tok = tokenizer()
        model = tiny_gpt(seed=1)
        with torch.no_grad():  # make <|endoftext|> the argmax everywhere: logits = ln_f(x) @ wte.T, ln_f output = bias
            model.transformer.ln_f.weight.zero_()
            model.transformer.ln_f.bias.copy_(torch.ones(16))
            model.transformer.wte.weight.mul_(0.01)
            model.transformer.wte.weight[tok.eot_token] = 1.0
        p = save_ckpt(model, tmp_path / "eot.pt")
        ret, out = run(capsys, ["--ckpt", p, "--prompt", PROMPT, "--max-new-tokens", "5", "--temperature", "0",
                                "--num-samples", "2"])
        assert lines(out) == [PROMPT, PROMPT], (
            f"a model that always predicts <|endoftext|> (id {tok.eot_token}) must print just the prompt: the CLI "
            f"passes stop_token=50256 and cuts each sample before its first <|endoftext|>. Observed {lines(out)!r}. "
            f""
        )

    def test_newlines_are_escaped_one_line_per_sample(self, capsys, tmp_path):
        ckpt = make_ckpt(tmp_path)
        ret, out = run(capsys, ["--ckpt", ckpt, "--prompt", "Roses\nare", "--max-new-tokens", "3", "--num-samples", "2"])
        ls = lines(out)
        assert len(ls) == 2 and all(line.startswith("Roses\\nare") for line in ls), (
            f"each sample must be printed on ONE line, with every newline character shown as the two characters "
            f"backslash and n; observed {ls!r}."
        )
        assert ret[0].startswith("Roses\nare"), "main's returned strings keep the real newline (only printing escapes it)"

    def test_runs_as_a_module(self):
        cli_main()
        r = subprocess.run([sys.executable, "-m", CLI, "--help"], cwd=REPO, capture_output=True, text=True, timeout=60)
        assert r.returncode == 0 and "--num-samples" in r.stdout, (
            f"`python -m mygpt.cli.generate --help` failed (exit {r.returncode}): {r.stderr[-500:]}. The file needs "
            f"`if __name__ == \"__main__\": main()` at the bottom."
        )


@pytest.mark.network
def test_cli_real_gpt2_matches_hugging_face(capsys):
    """--ckpt gpt2 --top-k 50 --seed 42 --num-samples 4 writes the same 4 samples as HF's seeded sampler."""
    from mygpt_support.assets import gpt2_weights_cached

    if gpt2_weights_cached() is None:
        pytest.skip("GPT-2 weights are not cached in ~/.cache/mygpt/gpt2/ (548 MB); see Module 09 notebook §2.")
    tokenizer()
    gold = json.loads((FIX / "m17_hf_sampling.json").read_text(encoding="utf-8"))["cases"][0]
    ret, out = run(capsys, ["--ckpt", "gpt2", "--prompt", PROMPT, "--max-new-tokens", "24", "--top-k", "50",
                            "--seed", "42", "--num-samples", "4"])
    assert ret == gold["texts"], (
        f"expected Hugging Face's 4 samples {gold['texts']!r}; observed {ret!r}."
    )
