"""Module 11 — checkpoints: save everything a run needs to continue, and load it back.

YOU write the four functions below the marker, including the ``def`` lines. This docstring
is the CONTRACT; save_checkpoint / load_checkpoint signatures are FROZEN.
notebook §12 (Task 9) explains why each entry exists.

-----------------------------------------------------------------------------------------
capture_rng_state() -> dict
    The state of every random number generator a run may use, as a dict with exactly
    these keys:
        "torch"   the torch CPU generator's state (a uint8 CPU tensor)
        "cuda"    the states of all CUDA devices' generators, or None when CUDA is not
                  available
        "numpy"   numpy's global generator state (np.random)
        "python"  the state of Python's random module
    notebook §12 shows what capturing and restoring a generator state means.

restore_rng_state(state: dict) -> None
    The inverse: after restore_rng_state(s), the generators produce exactly what they
    produced right after s was captured. It must also work when the "torch" entry arrives
    on another device (a checkpoint loaded with map_location="cuda").
    Restore "cuda" only when it is not None and CUDA is available.

save_checkpoint(path, model, optimizer, step: int, loader_state: dict, cfg: TrainConfig,
                rng_state: dict, extra: dict | None = None) -> None
    Writes ONE file at `path` with torch.save, creating missing parent folders. The saved
    object is a dict with (at least) these keys:
        "model"         model.state_dict()
        "optimizer"     optimizer.state_dict()       (AdamW's moments: without them a
                                                       resumed run is a different run)
        "step"          step, an int: the number of optimizer steps already taken
        "config"        dataclasses.asdict(cfg)       (plain dicts, readable without your classes)
        "loader_state"  loader_state as given, e.g. {"train": {"shard_index": 0, "position": 64}}
        "rng"           rng_state as given (from capture_rng_state())
        "val_loss"      None unless extra provides it
        "meta"          {"time": <ISO-8601 string>, "git_sha": None, "torch_version": torch.__version__,
                         "world_size": 1}
    Then every key of `extra` (if given) is written into the top-level dict, replacing a
    default of the same name (so extra={"val_loss": 4.2} sets "val_loss").
    Optional, recommended: make the write atomic, so a crash mid-write never leaves a
    half-written checkpoint at `path` (notebook §12).

load_checkpoint(path, model, optimizer=None, map_location="cpu") -> dict
    Reads a file written by save_checkpoint, placing its tensors on map_location. The
    file holds numpy and Python RNG states, which torch.load's default safe mode refuses;
    notebook §12 shows the error and the way around it (only load checkpoints you wrote
    yourself). Loads "model" into `model` and, if
    `optimizer` is given, "optimizer" into it. Returns the saved dict WITHOUT the entries it
    loaded: never "model"; "optimizer" only when an optimizer was given.
    Example: d = load_checkpoint("ckpt_000005.pt", model, opt); d["step"] == 5.

Allowed: torch, numpy, random, os, dataclasses, datetime, pathlib.
-----------------------------------------------------------------------------------------
"""

from __future__ import annotations

import os
import random
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch

# Write your code below this line.

def capture_rng_state():
  out = {
  "torch": torch.get_rng_state(),
  "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
  "numpy": np.random.get_state(),
  "python": random.getstate()
  }

  return out

def restore_rng_state(state: dict):
  torch.set_rng_state(state["torch"].cpu())
  if state["cuda"] is not None and torch.cuda.is_available():
    torch.cuda.set_rng_state_all(state["cuda"])
  np.random.set_state(state["numpy"])
  random.setstate(state["python"])

def save_checkpoint(path, model, optimizer, step: int, loader_state: dict, cfg: TrainConfig,
                    rng_state: dict, extra: dict | None = None):
  Path(path).parent.mkdir(parents=True, exist_ok=True)
  state = {
    "model": model.state_dict(),
    "optimizer" : optimizer.state_dict(),
    "step" : step,
    "config": asdict(cfg),
    "loader_state" : loader_state,
    "rng" : rng_state,
    "val_loss" : None,
    "meta" : {"time": datetime.now(timezone.utc).isoformat(), "git_sha": None, 
              "torch_version": torch.__version__, "world_size": 1}
  }
  if extra is not None:
    for key, val in extra.items():
      state[key] = val
  torch.save(state, path)

def load_checkpoint(path, model, optimizer=None, map_location="cpu"):
  saved = torch.load(path, map_location=map_location, weights_only=False)
  model.load_state_dict(saved["model"])
  del saved["model"]
  if optimizer is not None:
    optimizer.load_state_dict(saved["optimizer"])
    del saved["optimizer"]
  return saved
