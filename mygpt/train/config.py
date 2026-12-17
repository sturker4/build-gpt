"""Module 11 — TrainConfig: every number a training run needs, in one object, loaded from TOML.

YOU write everything in this file below the marker, including the ``class``/``def`` lines.
This docstring is the CONTRACT. Field names are FROZEN: the trainer, the
checkpoint (which stores ``asdict(cfg)``), Module 14 and the config files in ``configs/``
use them. notebook §4 (Task 1) explains every piece.

-----------------------------------------------------------------------------------------
@dataclass
class TrainConfig
    Fields, in exactly this order. The first three have no default; every other default is
    the GPT-3-small recipe of the real run, except dtype and device, whose
    defaults are safe on a laptop.

        model: GPTConfig            # the model's shape (your Module 09 dataclass)
        data_dir: str               # folder of *_train_*.bin / *_val_*.bin shards (Module 10)
        out_dir: str                # where checkpoints go (Task 9)
        B: int = 16                 # micro-batch: sequences per forward/backward
        T: int = 1024               # tokens per sequence
        total_batch_size: int = 524288   # tokens per OPTIMIZER step (2**19); see Task 5
        max_steps: int = 19073      # optimizer steps in the run
        warmup_steps: int = 715     # linear warmup length (Task 4)
        max_lr: float = 6e-4        # peak learning rate
        min_lr: float = 6e-5        # final learning rate (max_lr / 10)
        weight_decay: float = 0.1   # AdamW decay for the 2-D parameter group (Module 09 Task 5)
        betas: tuple[float, float] = (0.9, 0.95)
        grad_clip: float = 1.0      # max global gradient norm; 0 (or less) = do not clip (Task 6)
        eval_interval: int = 250    # evaluate every this many steps; 0 = never (Task 8)
        eval_batches: int = 20      # val batches per evaluation (Task 7)
        log_interval: int = 10      # PRINT a line every this many steps; 0 = never print (Task 8)
        ckpt_interval: int = 1000   # checkpoint every this many steps; 0 = never (Task 9)
        seed: int = 1337            # the caller seeds torch with it before building the model
        dtype: str = "float32"      # "float32" | "bfloat16"; stored now, used in Module 12
        compile: bool = False       # torch.compile; stored now, used in Module 12
        log_dir: str = "logs/run"   # train.jsonl goes here (Task 8)
        device: str = "auto"        # "auto" (cuda if available, else cpu), "cpu", "cuda", ...

    Example: TrainConfig(model=GPTConfig(n_layer=2), data_dir="data/x", out_dir="ckpt").T == 1024
    and dataclasses.asdict(...) turns it into a nested dict (model becomes a dict too).

load_config(path: str | Path) -> TrainConfig
    Read a TOML file (notebook §4 shows the format; configs/tiny_cpu.toml is an example).
    Top-level keys are TrainConfig field names; the table [model] holds GPTConfig fields.
    Rules:
      - the [model] table becomes a GPTConfig (fields not given keep GPTConfig's defaults);
      - betas, a TOML array (a Python list after reading), becomes a tuple;
      - a key that is not a field name must raise an error (TypeError is what the dataclass
        raises by itself; do not silently drop it: a typo like "max_lrr" would otherwise
        train with the default);
      - a file without a [model] table must raise an error (KeyError or TypeError).
    Example: load_config("configs/tiny_cpu.toml").model.n_layer == 4 and its betas == (0.9, 0.95).

Allowed: dataclasses, tomllib (standard library, Python 3.11+), pathlib, your GPTConfig.
-----------------------------------------------------------------------------------------
"""

from __future__ import annotations

import tomllib
from dataclasses import dataclass
from pathlib import Path

# PROVIDED — do not edit. Your Module 09 GPTConfig; a clear message if it is missing.
try:
    from mygpt.model.gpt import GPTConfig
except ImportError as _err:
    raise NotImplementedError(
        "M11: Module 09 is a prerequisite. mygpt/train/config.py imports GPTConfig from "
        "mygpt/model/gpt.py, which does not define it yet. Finish Module 09 first "
        f"(uv run pytest modules/09_gpt2_model -q). Original error: {_err}"
    ) from None

# Write your code below this line.
@dataclass
class TrainConfig:
  model: GPTConfig
  data_dir: str
  out_dir: str
  B: int = 16
  T: int = 1024
  total_batch_size: int = 524288
  max_steps: int = 19073
  warmup_steps: int = 715
  max_lr: float = 6e-4
  min_lr: float = 6e-5
  weight_decay: float = 0.1
  betas: tuple[float, float] = (0.9, 0.95)
  grad_clip: float = 1.0
  eval_interval: int = 250
  eval_batches: int = 20
  log_interval: int = 10
  ckpt_interval: int = 1000
  seed: int = 1337
  dtype: str = "float32"
  compile: bool = False
  log_dir: str = "logs/run"
  device: str = "auto"

def load_config(path: str | Path):
  toml = tomllib.load(open(path, "rb"))
  if toml["betas"] is not None:
    toml["betas"] = tuple(toml["betas"])
  if toml["model"] is None:
    raise KeyError
  toml["model"] = GPTConfig(**toml["model"])
  return TrainConfig(**toml)
