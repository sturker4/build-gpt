"""Module 11 tests for mygpt/train/config.py (TrainConfig, load_config; Task 1).

Expected values: the field list and defaults are the contract, the
GPT-3-small recipe); the config files are the provided configs/tiny_cpu.toml and
configs/gpt2_124m_gpt3_recipe.toml. The token arithmetic in comments is by hand:
19,073 steps * 524,288 tokens = 9,999,745,024 tokens (one pass over ~10B tokens);
524,288 / (16 * 1024 * 1 GPU) = 32 micro-steps per optimizer step.
"""

from __future__ import annotations

import dataclasses
import importlib
from pathlib import Path

import pytest

from mygpt_support.testing import learner_attr

ROOT = Path(__file__).resolve().parents[3]
TINY = ROOT / "configs" / "tiny_cpu.toml"
RECIPE = ROOT / "configs" / "gpt2_124m_gpt3_recipe.toml"

FIELDS = ["model", "data_dir", "out_dir", "B", "T", "total_batch_size", "max_steps", "warmup_steps", "max_lr",
          "min_lr", "weight_decay", "betas", "grad_clip", "eval_interval", "eval_batches", "log_interval",
          "ckpt_interval", "seed", "dtype", "compile", "log_dir", "device"]
DEFAULTS = dict(B=16, T=1024, total_batch_size=524288, max_steps=19073, warmup_steps=715, max_lr=6e-4, min_lr=6e-5,
                weight_decay=0.1, betas=(0.9, 0.95), grad_clip=1.0, eval_interval=250, eval_batches=20,
                log_interval=10, ckpt_interval=1000, seed=1337, dtype="float32", compile=False, log_dir="logs/run",
                device="auto")


def gptconfig():
    try:
        return learner_attr("mygpt.model.gpt", "GPTConfig", "M09")
    except NotImplementedError:
        raise NotImplementedError(
            "M11: Module 09 is a prerequisite: mygpt/model/gpt.py must define GPTConfig. Finish it first "
            "(uv run pytest modules/09_gpt2_model -q)."
        ) from None


def cfg_attr(name):
    gptconfig()
    importlib.import_module("mygpt.train.config")
    return learner_attr("mygpt.train.config", name, "M11")


class TestTrainConfig:
    def test_is_dataclass_with_fields_in_order(self):
        TC = cfg_attr("TrainConfig")
        assert dataclasses.is_dataclass(TC), f"TrainConfig must be a @dataclass."
        names = [f.name for f in dataclasses.fields(TC)]
        assert names == FIELDS, (
            f"TrainConfig fields must be exactly, in order:\n  {FIELDS}\nobserved:\n  {names}\n"
            f"(the checkpoint stores asdict(cfg) and the TOML keys are these names)."
        )

    def test_defaults_are_the_recipe(self):
        TC, GC = cfg_attr("TrainConfig"), gptconfig()
        c = TC(model=GC(), data_dir="d", out_dir="o")
        wrong = {k: (getattr(c, k), v) for k, v in DEFAULTS.items() if getattr(c, k) != v}
        assert not wrong, f"defaults differ from the contract (field: (observed, expected)): {wrong}."
        with pytest.raises(TypeError):
            TC(data_dir="d", out_dir="o")  # model, data_dir, out_dir have no default

    def test_asdict_is_nested_plain_dicts(self):
        TC, GC = cfg_attr("TrainConfig"), gptconfig()
        d = dataclasses.asdict(TC(model=GC(n_layer=2), data_dir="d", out_dir="o"))
        assert isinstance(d["model"], dict) and d["model"]["n_layer"] == 2, (
            f"asdict(cfg)['model'] should be a dict holding the GPTConfig fields; observed {d['model']!r}. "
            f"The model field must hold a GPTConfig dataclass instance."
        )

    def test_load_tiny_cpu(self):
        load_config, GC = cfg_attr("load_config"), gptconfig()
        c = load_config(TINY)
        assert isinstance(c.model, GC), (
            f"the [model] table must become a GPTConfig; observed {type(c.model).__name__}."
        )
        assert (c.model.n_layer, c.model.n_head, c.model.n_embd, c.model.block_size) == (4, 4, 128, 64), (
            f"tiny_cpu.toml has n_layer 4, n_head 4, n_embd 128, block_size 64; observed {c.model}"
        )
        assert isinstance(c.betas, tuple) and c.betas == (0.9, 0.95), (
            f"betas must be a tuple (TOML arrays arrive as lists); observed {c.betas!r}."
        )
        assert (c.B, c.T, c.total_batch_size, c.device, c.log_dir) == (8, 64, 1024, "cpu", "logs/tiny_cpu"), (
            f"top-level values not read: B={c.B}, T={c.T}, total_batch_size={c.total_batch_size}, "
            f"device={c.device!r}, log_dir={c.log_dir!r}"
        )
        assert c.T == c.model.block_size

    def test_load_recipe_token_arithmetic(self):
        c = cfg_attr("load_config")(RECIPE)
        assert c.total_batch_size == 2**19 and c.max_steps == 19073 and c.warmup_steps == 715
        assert c.max_steps * c.total_batch_size == 9_999_745_024  # ~10B tokens: one epoch of FineWeb-Edu 10B
        assert c.total_batch_size // (c.B * c.T * 1) == 32 and c.total_batch_size % (c.B * c.T) == 0
        assert (c.max_lr, c.min_lr, c.weight_decay, c.grad_clip, c.dtype) == (6e-4, 6e-5, 0.1, 1.0, "bfloat16")
        assert c.model.vocab_size == 50304 and c.model.n_layer == 12

    def test_unknown_key_raises(self, tmp_path):
        load_config = cfg_attr("load_config")
        p = tmp_path / "typo.toml"
        p.write_text(TINY.read_text().replace("max_lr = 1e-3", "max_lrr = 1e-3"))
        with pytest.raises(Exception) as ei:
            load_config(p)
        assert not isinstance(ei.value, NotImplementedError)

    def test_missing_model_table_raises(self, tmp_path):
        load_config = cfg_attr("load_config")
        text = TINY.read_text()
        p = tmp_path / "nomodel.toml"
        p.write_text(text[: text.index("[model]")])
        with pytest.raises((KeyError, TypeError)):
            load_config(p)
