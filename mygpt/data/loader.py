"""Module 10 — DataLoaderLite: walk token shards sequentially and hand out (x, y) batches.

Everything in this file is YOURS to write: there is no ``class`` line yet. This docstring
is the CONTRACT that Module 11 (training loop), Module 12 (checkpoint/resume) and Module
14 (multi-GPU) rely on. notebook §7-§10 explain every rule below with pictures.

Allowed: the standard library, ``numpy``, ``torch``, and your ``load_datafile`` from
``mygpt/data/prepare.py`` (Task 2; write it first). The import below brings in the whole
``prepare`` module, so call it as ``prepare.load_datafile(path)``. (Importing the module
rather than the name keeps this file importable before Task 2 exists.)

CONTRACT
========

``class DataLoaderLite``

    ``DataLoaderLite(data_dir: str | Path, split: str, B: int, T: int,
                     process_rank: int = 0, num_processes: int = 1)``
        ``data_dir``: folder of ``.bin`` files written by ``write_datafile``.
        ``split``: ``"train"`` or ``"val"``. The loader's shards are the files in
            ``data_dir`` whose names match ``*_{split}_*.bin`` (any prefix), in sorted
            filename order. If there are none, raise ``ValueError`` naming the folder and
            the pattern.
        ``B``, ``T``: batch size and sequence length of every batch.
        ``process_rank``, ``num_processes``: this process's number ``r`` and the number
            of processes ``P`` sharing the data (Module 14); defaults = one process.
        After construction the loader is in the ``reset()`` state.

    ``reset(self) -> None``
        Go back to the start: shard 0, at this rank's first batch position (see the walk
        rules below).

    ``next_batch(self) -> tuple[Tensor, Tensor]``
        Returns ``(x, y)``, each of shape ``(B, T)``, ``torch.int64``, on the CPU. ``x`` is
        ``B*T`` consecutive tokens of the current shard, row after row; ``y`` is the same
        window one token later (each ``x`` token's next token), so a batch reads
        ``B*T + 1`` tokens.
        Walk order (the tests compare every batch and state with build-nanogpt's
        ``DataLoaderLite``; notebook §7-§9 work it through). With ``P = num_processes`` and
        ``r = process_rank``:
          - in each shard, rank r's first batch starts at token ``r*B*T``, and each later
            batch of that rank starts ``P*B*T`` tokens after its previous one (the ranks
            interleave, one ``B*T`` piece each per round);
          - shard switch: if, after a batch, the rank's next start leaves fewer than
            ``P*B*T + 1`` tokens before the end of the shard (a whole round plus the final
            target, counted from this rank's own next start), the loader moves to the next
            shard instead, wrapping from the last shard back to shard 0, and starts there
            at ``r*B*T``. The tokens left over at the end of the old shard are skipped.
        Example (one shard holding tokens 0, 1, ..., 39; B=2, T=4; one process):
          call 1 -> x = [[0,1,2,3],[4,5,6,7]],    y = [[1,2,3,4],[5,6,7,8]]
          call 2 -> x = [[8,...,11],[12,...,15]], ...
          calls 3 and 4 start at 16 and 24; call 5 is call 1 again (a batch at 32 would
          need token 40), so tokens 32..39 are never inputs. (notebook §7 tabulates it.)
        Same shard, two processes: rank 0's batches start at 0, 16, 0, 16, ...; rank 1's
        at 8, 8, 8, ... (notebook §9).

    ``state_dict(self) -> dict``
        The loader's position as plain Python ints, enough to resume exactly:
        ``{"shard_index": <current shard number>, "position": <current p>}``
        (the values AFTER the last ``next_batch``, i.e. where the next batch starts).
        The dict has exactly these two keys.

    ``load_state_dict(self, state: dict) -> None``
        Restore a ``state_dict()``: load shard ``state["shard_index"]`` and set the position,
        so the next ``next_batch()`` returns exactly what the saved loader would have
        returned next. (The loader must be built with the same data_dir, split, B, T,
        process_rank and num_processes.)

MODULE 14 TRANSITION (supersedes the per-rank shard-end check ONLY when enabled)
    Add an attribute ``synchronized_shards: bool``, default False. Module 10's reference
    comparison stays unchanged by default. ``make_loaders`` in Module 14 enables it on
    BOTH train and val loaders for every real distributed run.
    When True, shard boundaries are decided from the GLOBAL ROUND, the same on all ranks:
    after advancing position, identify the next round's rank-0 start, then check whether
    one FULL round of num_processes * B*T inputs plus the final target fits. All ranks
    switch shard on the same call. A trailing incomplete round is dropped; ranks never
    borrow from another shard within a batch. Each shard must have at least
    num_processes * B*T + 1 tokens; raise ValueError naming the complete round if not.
    With B*T=8, P=2, and tokens 0..39, starts per rank are [0,16,0,...] and [8,24,8,...].
    No distributed communication belongs in the loader: synchronized decisions follow
    from identical shard lists and sizes. State remains exactly the two original keys;
    load_state_dict retains the constructed loader's synchronized_shards mode.

"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from mygpt.data import prepare

# Write your code below this line.

class DataLoaderLite:
  def __init__(self, data_dir, split, B, T, process_rank=0, num_processes=1):
    self.B = B
    self.T = T
    self.rank = process_rank
    self.n_processes = num_processes
    self.shard_files = sorted(Path(data_dir).glob(f"*_{split}_*.bin"))
    if not self.shard_files:
      raise ValueError("Couldn't find any shard files")
    self.synchronized_shards = False
    self.reset()
  
  def reset(self):
    self.shard_idx = 0
    self.p = self.B * self.T * self.rank
    self.tokens = prepare.load_datafile(self.shard_files[self.shard_idx])
  
  def next_batch(self):
    round_tokens = self.n_processes * self.B * self.T + 1
    if len(self.tokens) < round_tokens:
      raise ValueError(f"shard has {len(self.tokens)} tokens, too small for one complete round of {round_tokens} tokens")
    tokens = self.tokens[self.p:self.p+self.B*self.T+1]
    x = tokens[:-1]
    y = tokens[1:]
    x_64 = torch.from_numpy(x.astype(np.int64)).view(self.B, self.T)
    y_64 = torch.from_numpy(y.astype(np.int64)).view(self.B, self.T)
    self.p += self.B * self.T * self.n_processes
    start = self.p if not self.synchronized_shards else self.p - self.rank * self.B * self.T

    if start + self.B*self.T*self.n_processes + 1 > len(self.tokens):
      self.shard_idx = (self.shard_idx + 1) % len(self.shard_files)
      self.p = self.B * self.T * self.rank
      self.tokens = prepare.load_datafile(self.shard_files[self.shard_idx])
    return x_64, y_64
   
  def state_dict(self):
    return {"shard_index": self.shard_idx, "position": self.p}

  def load_state_dict(self, state):
    self.shard_idx = state["shard_index"]
    self.p = state["position"]
    self.tokens = prepare.load_datafile(self.shard_files[self.shard_idx])
