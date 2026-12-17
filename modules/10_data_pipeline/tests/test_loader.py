"""Module 10 tests for mygpt/data/loader.py (DataLoaderLite; Tasks 4-7).

Where the expected values come from:
- tests/fixtures/shards/tiny40/: one train file holding tokens 0, 1, ..., 39 and one val
  file holding 1000, ..., 1019. The expected batches for B=2, T=4 are written out by hand
  below; notebook §7 and §9 work them out step by step.
- tests/fixtures/shards/two_shard/: two train files of 57 and 41 random token ids (the
  first three are 65535, 50256, 0) and one val file.
- tests/fixtures/upstream_loader_states.json: the batches and (shard, position) after each
  of 12 calls, produced by running Karpathy's build-nanogpt DataLoaderLite (commit in the
  file and in PROVENANCE.md) on the two_shard files, for several B, T and process counts.

All fixture .bin files were written privately with plain numpy from the notebook §4 format
definition. Your loader reads them through your load_datafile (Task 2), so finish Task 2
first.

Failure messages say what was compared and what was observed. They never say how to fix the code.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch

from mygpt_support.testing import learner_attr

FIXTURES = Path(__file__).resolve().parent / "fixtures"
TINY = FIXTURES / "shards" / "tiny40"
TWO = FIXTURES / "shards" / "two_shard"
UP = json.loads((FIXTURES / "upstream_loader_states.json").read_text(encoding="utf-8"))


def Loader(*args, **kwargs):
    return learner_attr("mygpt.data.loader", "DataLoaderLite", "M10")(*args, **kwargs)


def r(a, b):
    """Rows of consecutive integers a..b-1 as a list (helper for writing expected batches)."""
    return list(range(a, b))


def batch_lists(loader, n):
    out = []
    for _ in range(n):
        x, y = loader.next_batch()
        out.append((x.tolist(), y.tolist()))
    return out


def _cfg_id(c):
    return f"B{c['B']}-T{c['T']}-rank{c['process_rank']}of{c['num_processes']}"


SINGLE = [c for c in UP["configs"] if c["num_processes"] == 1]
MULTI = [c for c in UP["configs"] if c["num_processes"] > 1]


# --------------------------------------------------------------------------- Task 4
class TestLoaderBasics:
    def test_shapes_dtype_device(self):
        x, y = Loader(TINY, "train", B=2, T=4).next_batch()
        assert isinstance(x, torch.Tensor) and isinstance(y, torch.Tensor), (
            f"next_batch must return two torch tensors, observed {type(x).__name__}, {type(y).__name__}. "
            f""
        )
        assert x.shape == (2, 4) and y.shape == (2, 4), (
            f"expected x, y of shape (B, T) = (2, 4), observed {tuple(x.shape)}, {tuple(y.shape)}."
        )
        assert x.dtype == torch.int64 and y.dtype == torch.int64, (
            f"expected int64 (the model's embedding lookup needs it), observed {x.dtype}, {y.dtype}. "
            f""
        )
        assert x.device.type == "cpu" and y.device.type == "cpu", "the loader returns CPU tensors; the trainer moves them"

    def test_shift_property(self):
        x, y = Loader(TINY, "train", B=2, T=4).next_batch()
        assert torch.equal(x.flatten()[1:], y.flatten()[:-1]), (
            f"read as one stream, y must be x shifted left by one token (notebook §7 'The +1').\n  x = {x.tolist()}\n"
            f"  y = {y.tolist()}\n"
        )

    def test_hand_written_walk_one_process(self):
        # notebook §7 "Worked walk": 40 tokens 0..39, B=2, T=4, one process. B*T = 8.
        expected = [
            ([r(0, 4), r(4, 8)], [r(1, 5), r(5, 9)]),        # p = 0, then p = 8
            ([r(8, 12), r(12, 16)], [r(9, 13), r(13, 17)]),  # p = 8, then p = 16
            ([r(16, 20), r(20, 24)], [r(17, 21), r(21, 25)]),  # p = 16, then p = 24
            ([r(24, 28), r(28, 32)], [r(25, 29), r(29, 33)]),  # p = 24 -> p = 32: 32 + 9 = 41 > 40, wrap, p = 0
            ([r(0, 4), r(4, 8)], [r(1, 5), r(5, 9)]),        # back at the start (only one shard)
        ]
        got = batch_lists(Loader(TINY, "train", B=2, T=4), 5)
        for k, (g, e) in enumerate(zip(got, expected), start=1):
            assert g == e, (
                f"call {k}: expected x = {e[0]}, y = {e[1]}; observed x = {g[0]}, y = {g[1]}. "
                f"notebook §7 'Worked walk'."
            )

    def test_split_selects_its_own_files(self):
        x, y = Loader(TINY, "val", B=2, T=4).next_batch()
        assert x.tolist() == [r(1000, 1004), r(1004, 1008)], (
            f"split='val' must read *_val_*.bin (tokens 1000..1019 here), observed x = {x.tolist()}. "
            f""
        )

    def test_no_matching_files_raises(self, tmp_path):
        with pytest.raises(ValueError):
            Loader(tmp_path, "train", B=2, T=4)

    def test_large_token_ids_survive(self):
        x, _ = Loader(TWO, "train", B=2, T=4).next_batch()
        assert x[0, :3].tolist() == [65535, 50256, 0], (
            f"the first three tokens on disk are 65535, 50256, 0; observed {x[0, :3].tolist()}. A negative value "
            f"means the uint16 ids went through a signed 16-bit type (notebook §4 'dtypes')."
        )


# --------------------------------------------------------------------------- Task 5
class TestLoaderShards:
    def test_tail_that_cannot_fill_a_batch_is_skipped(self):
        seen = set()
        loader = Loader(TINY, "train", B=2, T=4)
        for _ in range(8):
            x, _ = loader.next_batch()
            seen.update(x.flatten().tolist())
        assert seen == set(range(32)), (
            f"over 8 calls (two passes over the 40-token shard), x should cover exactly tokens 0..31: the window at "
            f"32 would need a target at position 40, which does not exist. Observed tokens "
            f"{sorted(seen)[:3]}...{sorted(seen)[-3:]} ({len(seen)} distinct)."
        )

    @pytest.mark.parametrize("cfg", SINGLE, ids=_cfg_id)
    def test_matches_upstream_across_shards(self, cfg):
        loader = Loader(TWO, "train", B=cfg["B"], T=cfg["T"])
        for k, call in enumerate(cfg["calls"], start=1):
            x, y = loader.next_batch()
            assert x.tolist() == call["x"] and y.tolist() == call["y"], (
                f"{_cfg_id(cfg)}, call {k}: batch differs from build-nanogpt's DataLoaderLite. Its state after the "
                f"PREVIOUS call was {cfg['calls'][k - 2]['state_after'] if k > 1 else 'fresh'}. Expected x = "
                f"{call['x']}, observed {x.tolist()}. Shard lengths: {UP['shard_lengths']}."
            )


# --------------------------------------------------------------------------- Task 6
class TestLoaderMultiProcess:
    def test_hand_written_two_processes(self):
        # notebook §9 "Two processes": 40 tokens, B=2, T=4, P=2. Each round consumes 2 * 8 = 16 tokens.
        # rank 0 starts at 0 and advances 16; rank 1 starts at 8 and advances 16.
        # rank 0: p=0 -> 16 (16+17=33 <= 40, ok) -> batch at 16 -> 32 (32+17=49 > 40, wrap to 0)
        # rank 1: p=8 -> 24 (24+17=41 > 40, wrap to 8): rank 1 gets the window at 8 every time
        rank0 = [[r(0, 4), r(4, 8)], [r(16, 20), r(20, 24)], [r(0, 4), r(4, 8)]]
        rank1 = [[r(8, 12), r(12, 16)], [r(8, 12), r(12, 16)], [r(8, 12), r(12, 16)]]
        for rank, expected in [(0, rank0), (1, rank1)]:
            got = [g[0] for g in batch_lists(Loader(TINY, "train", B=2, T=4, process_rank=rank, num_processes=2), 3)]
            assert got == expected, (
                f"rank {rank} of 2, x for calls 1-3: expected {expected}, observed {got}. notebook §9 'Two processes'. "
                f""
            )

    @pytest.mark.parametrize("cfg", MULTI, ids=_cfg_id)
    def test_matches_upstream(self, cfg):
        loader = Loader(TWO, "train", B=cfg["B"], T=cfg["T"], process_rank=cfg["process_rank"],
                        num_processes=cfg["num_processes"])
        for k, call in enumerate(cfg["calls"], start=1):
            x, y = loader.next_batch()
            assert x.tolist() == call["x"] and y.tolist() == call["y"], (
                f"{_cfg_id(cfg)}, call {k}: batch differs from build-nanogpt's DataLoaderLite. Expected x = "
                f"{call['x']}, observed {x.tolist()}. Shard lengths: {UP['shard_lengths']}."
            )

    def test_two_processes_interleave_to_the_one_process_stream(self):
        # B=2, T=4 on two_shard (57 and 41 tokens).
        # One process, calls 1-7 read shard 0 at p = 0, 8, ..., 48; calls 8-12 read shard 1 at p = 0, ..., 32.
        # Two processes: rank 0 reads shard 0 at 0, 16, 32 and rank 1 at 8, 24, 40; the one-process window at 48
        # has no partner for rank 1 (its round would not fit) and is skipped. Then shard 1: rank 0 at 0, 16;
        # rank 1 at 8, 24 (the window at 32 is skipped for the same reason).
        # The fixture lengths (57, 41) are chosen so both ranks switch shards on the SAME call, which keeps
        # them in step and makes this interleave equality hold here. In general each rank applies the
        # shard-end check from its own position, so on other shard lengths one rank can switch a call
        # earlier than the other (notebook §9 "Several processes"); only disjointness within a pass is general.
        one = batch_lists(Loader(TWO, "train", B=2, T=4), 12)
        r0 = batch_lists(Loader(TWO, "train", B=2, T=4, process_rank=0, num_processes=2), 5)
        r1 = batch_lists(Loader(TWO, "train", B=2, T=4, process_rank=1, num_processes=2), 5)
        interleaved = [b for pair in zip(r0, r1) for b in pair]
        expected = one[0:6] + one[7:11]
        for k, (g, e) in enumerate(zip(interleaved, expected)):
            assert g == e, (
                f"interleaving rank 0 and rank 1 batches (r0 call 1, r1 call 1, r0 call 2, ...) should reproduce the "
                f"one-process stream minus each shard's unpartnered last window; mismatch at interleaved item {k}. "
                f"Expected x = {e[0]}, observed {g[0]}."
            )
        rows0 = {tuple(row) for b in r0[:3] for row in b[0]}
        rows1 = {tuple(row) for b in r1[:3] for row in b[0]}
        assert not rows0 & rows1, "within one pass over shard 0, the two ranks must never read the same window"


# --------------------------------------------------------------------------- Task 7
class TestLoaderState:
    def test_fresh_state(self):
        s0 = Loader(TINY, "train", B=2, T=4).state_dict()
        s1 = Loader(TINY, "train", B=2, T=4, process_rank=1, num_processes=2).state_dict()
        assert (s0.get("shard_index"), s0.get("position")) == (0, 0), (
            f"a fresh one-process loader: expected shard_index 0, position 0; observed {s0}."
        )
        assert (s1.get("shard_index"), s1.get("position")) == (0, 8), (
            f"a fresh rank-1-of-2 loader with B*T = 8 starts at position 8; observed {s1}."
        )

    def test_state_is_plain_json(self):
        loader = Loader(TWO, "train", B=2, T=4)
        batch_lists(loader, 3)
        s = loader.state_dict()
        assert type(s["shard_index"]) is int and type(s["position"]) is int, (
            f"state values must be plain Python ints (not numpy or torch numbers) so checkpoints and JSON logs can "
            f"store them; observed types {type(s['shard_index']).__name__}, {type(s['position']).__name__}. "
            f""
        )
        json.dumps(s)

    @pytest.mark.parametrize("cfg", UP["configs"], ids=_cfg_id)
    def test_state_after_each_call_matches_upstream(self, cfg):
        loader = Loader(TWO, "train", B=cfg["B"], T=cfg["T"], process_rank=cfg["process_rank"],
                        num_processes=cfg["num_processes"])
        for k, call in enumerate(cfg["calls"], start=1):
            loader.next_batch()
            s = loader.state_dict()
            got = {"shard_index": s.get("shard_index"), "position": s.get("position")}
            assert got == call["state_after"], (
                f"{_cfg_id(cfg)}: state after call {k}: expected {call['state_after']} (build-nanogpt's "
                f"current_shard, current_position), observed {got}."
            )

    @pytest.mark.parametrize("k", [0, 3, 6, 7, 11])
    def test_resume_gives_the_same_next_batches(self, k):
        a = Loader(TWO, "train", B=2, T=4)
        batch_lists(a, k)
        state = json.loads(json.dumps(a.state_dict()))  # as if saved in a checkpoint and read back
        b = Loader(TWO, "train", B=2, T=4)
        b.load_state_dict(state)
        got, exp = batch_lists(b, 4), batch_lists(a, 4)
        assert got == exp, (
            f"after {k} calls, a fresh loader given the saved state must continue with exactly the same batches. "
            f"State was {state}; first expected x = {exp[0][0]}, observed {got[0][0]}."
        )

    def test_resume_on_a_different_rank(self):
        a = Loader(TWO, "train", B=2, T=4, process_rank=1, num_processes=2)
        batch_lists(a, 4)
        b = Loader(TWO, "train", B=2, T=4, process_rank=1, num_processes=2)
        b.load_state_dict(a.state_dict())
        assert batch_lists(b, 3) == batch_lists(a, 3), "resume must also work for rank 1 of 2"

    def test_reset(self):
        for rank, nproc in [(0, 1), (1, 2)]:
            loader = Loader(TWO, "train", B=2, T=4, process_rank=rank, num_processes=nproc)
            first = batch_lists(loader, 1)
            batch_lists(loader, 8)  # well into shard 1
            loader.reset()
            s = loader.state_dict()
            assert (s.get("shard_index"), s.get("position")) == (0, 8 * rank), (
                f"after reset(), rank {rank} of {nproc}: expected shard_index 0, position {8 * rank}; observed {s}. "
                f""
            )
            assert batch_lists(loader, 1) == first, f"after reset(), rank {rank}: the next batch must equal the very first one"
