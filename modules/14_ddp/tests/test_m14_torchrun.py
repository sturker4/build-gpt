"""Module 14 two-process tests (marker `ddp`): run with `uv run pytest modules/14_ddp -m ddp -q`.

One torchrun launch (2 processes, CPU, gloo, about 10-20 s) runs tests/ddp_check.py with
YOUR setup_ddp, make_loaders, Trainer and cleanup_ddp; each rank writes a JSON result and
the tests below read both. Where the expected values come from:

1. A direct full-batch PyTorch autograd oracle uses the same initial weights and token
   windows, raw-model logits, cross-entropy, backward and clipping. It does not call the
   learner's Trainer.train_step. Distributed gradients must match within 1e-6.
   Validation separately compares with a one-process Trainer using twice the evaluation
   batches, so it sees exactly the windows the two ranks see together.
2. DDP's own gradient all-reduces are counted with a communication hook
   (torch.distributed.algorithms.ddp_comm_hooks.default_hooks.allreduce_hook, wrapped).
3. File checks: each rank gets its OWN out_dir/log_dir, so a write by rank 1 is visible as
   a folder that should not exist.

The harness (mygpt_support/ddp_harness.py) kills both processes after TIMEOUT seconds, so
a rank stuck in a collective fails the test instead of hanging it.
"""

from __future__ import annotations

import json
import struct
import time
from pathlib import Path

import numpy as np
import pytest

from mygpt_support.testing import learner_attr

pytestmark = pytest.mark.ddp

SCRIPT = Path(__file__).with_name("ddp_check.py")
TIMEOUT = 180
GRAD_ATOL = 1e-6

_NEEDED = [
    ("mygpt.model.gpt", "GPT", "M09", "Module 09 is a prerequisite"),
    ("mygpt.model.gpt", "GPTConfig", "M09", "Module 09 is a prerequisite"),
    ("mygpt.data.loader", "DataLoaderLite", "M10", "Module 10 is a prerequisite"),
    ("mygpt.train.config", "TrainConfig", "M11", "Module 11 is a prerequisite"),
    ("mygpt.train.loop", "Trainer", "M11", "Module 11 is a prerequisite"),
    ("mygpt.train.ddp", "setup_ddp", "M14", None),
    ("mygpt.train.ddp", "cleanup_ddp", "M14", None),
    ("mygpt.train.ddp", "all_reduce_mean", "M14", None),
    ("mygpt.train.ddp", "make_loaders", "M14", None),
]


def bin_bytes(tokens):
    tokens = np.asarray(tokens, dtype=np.int64)
    return struct.pack("<256i", 20240520, 1, len(tokens), *([0] * 253)) + tokens.astype("<u2").tobytes()


@pytest.fixture(scope="module")
def run(tmp_path_factory):
    """Launch torchrun once; return (results by rank, seconds) or the exception to re-raise in each test."""
    try:
        for mod, name, tag, prereq in _NEEDED:
            try:
                learner_attr(mod, name, tag)
            except (NotImplementedError, ImportError) as err:
                if prereq:
                    raise NotImplementedError(f"M14: {prereq}: {mod.replace('.', '/')}.py must define {name}.") from None
                raise NotImplementedError(f"M14 (ddp test): {err}") from None
        from mygpt_support.ddp_harness import run_torchrun

        base = tmp_path_factory.mktemp("m14_ddp")
        data, work = base / "data", base / "work"
        data.mkdir()
        work.mkdir()
        (data / "syn_train_000000.bin").write_bytes(bin_bytes(np.random.default_rng(1).integers(0, 64, 6000)))
        (data / "syn_val_000000.bin").write_bytes(bin_bytes(np.random.default_rng(2).integers(0, 64, 2000)))
        t0 = time.perf_counter()
        proc = run_torchrun([str(SCRIPT), str(data), str(work)], nproc=2, timeout=TIMEOUT)
        dt = time.perf_counter() - t0
        results = {}
        for r in (0, 1):
            f = work / f"result_rank{r}.json"
            results[r] = json.loads(f.read_text()) if f.exists() else None
        for r in (0, 1):
            if results[r] is not None and "error" in results[r]:
                e = results[r]["error"]
                if e["type"] == "NotImplementedError":
                    raise NotImplementedError(e["message"])
                raise AssertionError(
                    f"rank {r} failed in phase '{e['phase']}' with {e['type']}: {e['message']}\n{e['traceback']}\n"
                    f""
                )
        if proc.returncode != 0 or results[0] is None or results[1] is None:
            tail = "\n".join(proc.stdout.splitlines()[-40:])
            raise AssertionError(f"torchrun exited with code {proc.returncode}; output tail:\n{tail}")
        return results, dt
    except BaseException as err:  # noqa: BLE001
        return err


def get(run):
    if isinstance(run, BaseException):
        raise run
    return run[0]


class TestTwoProcesses:
    def test_rank_specific_rng_resume_with_dropout(self, run):
        res = get(run)
        assert res[0]["io"]["rng_rank_count"] == 2 and res[0]["io"]["rng_ranks_differ"]
        for rank in (0, 1):
            state = res[rank]["resume"]
            assert state["parameter_maxdiff"] <= GRAD_ATOL, "resumed dropout run changed final parameters"
            assert all(state[key] for key in ("torch_rng_matches", "numpy_rng_matches", "python_rng_matches")), (
                f"rank {rank}: resumed dropout run must restore this rank's random stream"
            )

    def test_setup(self, run):
        res = get(run)
        for r in (0, 1):
            s = res[r]["setup"]
            assert (s["rank"], s["local_rank"], s["world_size"], s["device"], s["is_master"]) == (r, r, 2, "cpu", r == 0), (
                f"rank {r}: DDPInfo should be rank {r}, local_rank {r}, world_size 2, device 'cpu', is_master {r == 0}; "
                f"observed {s}."
            )
            assert s["initialized"] and s["backend"] == "gloo" and s["dist_rank"] == r, (
                f"rank {r}: after setup_ddp the default process group must exist with backend 'gloo' on a machine "
                f"without CUDA; observed initialized={s['initialized']}, backend={s['backend']}."
            )

    def test_loaders_disjoint_and_covering(self, run):
        res = get(run)
        a, b = res[0]["loaders"]["train_x"], res[1]["loaders"]["train_x"]
        single = res[0]["loaders"]["single_x"]
        rows = lambda batches: {tuple(row) for x in batches for row in x}  # noqa: E731
        assert not rows(a) & rows(b), (
            f"ranks 0 and 1 received {len(rows(a) & rows(b))} identical windows in their first 6 batches: the loaders "
            f"must be sharded by rank (process_rank, num_processes)."
        )
        interleaved = [x for pair in zip(a, b) for x in pair]
        assert interleaved == single, (
            f"rank 0's and rank 1's batches, interleaved (r0, r1, r0, ...), should equal the first 12 batches of one "
            f"unsharded loader. First batch rows: rank 0 {a[0][0][:4]}..., rank 1 {b[0][0][:4]}..., one-process "
            f"batches 0 and 1 {single[0][0][:4]}..., {single[1][0][:4]}...."
        )
        va, vb = res[0]["loaders"]["val_x"], res[1]["loaders"]["val_x"]
        assert va != vb, f"the val loader must be sharded too (both ranks got {va[0][0][:4]}...)."

    def test_wrapped_in_ddp_with_raw_model_kept(self, run):
        res = get(run)
        for r in (0, 1):
            w = res[r]["wrap"]
            assert w["is_real_ddp"] and w["wrapper_holds_raw"], (
                f"rank {r}: with a 2-process group, trainer.model should be a DistributedDataParallel whose .module "
                f"is the model you passed in; observed type {w['model_type']}."
            )
            assert w["raw_is_given_model"] and w["optimizer_on_raw_params"], (
                f"rank {r}: trainer.raw_model must be the plain model and the optimizer must hold exactly its "
                f"parameters; observed raw_model is model: {w['raw_is_given_model']}, optimizer on its parameters: "
                f"{w['optimizer_on_raw_params']}."
            )
            assert w["grad_accum"] == 2, f"rank {r}: grad_accum should be 128 / (2*16*2) = 2, observed {w['grad_accum']}"

    def test_averaged_grads_equal_one_process_double_batch(self, run):
        res = get(run)
        for r in (0, 1):
            st = res[r]["step"]
            missing = [n for n, d in st["grad_maxdiff"].items() if d is None]
            assert not missing, f"rank {r}: no gradient after train_step for {missing[:3]}."
            worst = max(st["grad_maxdiff"].items(), key=lambda kv: kv[1])
            assert worst[1] <= GRAD_ATOL, (
                f"rank {r}: after one train_step on 2 processes, every gradient should equal the one-process "
                f"gradient over the same 8 windows (grad_accum {st['ref_grad_accum']}) within {GRAD_ATOL}; the "
                f"largest difference is {worst[1]:.3e} in {worst[0]}. Check the sync flag and the loss division. "
                f""
            )
        assert res[0]["step"]["grad_sum"] == res[1]["step"]["grad_sum"], (
            f"the two ranks' gradients differ (sums {res[0]['step']['grad_sum']} vs {res[1]['step']['grad_sum']}): "
            f"they were not averaged across ranks after the last micro-step."
        )

    def test_one_gradient_all_reduce_per_step(self, run):
        res = get(run)
        calls = res[0]["step"]["allreduce_calls"]
        assert calls == 1, (
            f"with grad_accum 2, DDP should all-reduce the gradients once per optimizer step (the model is one "
            f"bucket), on the last micro-step only; a communication hook counted {calls}. "
            f""
        )

    def test_logged_loss_is_the_mean_over_ranks(self, run):
        res = get(run)
        l0, l1, ref = res[0]["step"]["loss"], res[1]["step"]["loss"], res[0]["step"]["ref_loss"]
        assert l0 == l1 and abs(l0 - ref) <= 1e-6, (
            f"train_step's 'loss' should be the mean over both ranks, the same on each, and equal to the "
            f"one-process loss over the same windows ({ref:.7f}); observed rank 0 {l0:.7f}, rank 1 {l1:.7f}. "
            f""
        )
        n0, ref_n = res[0]["step"]["grad_norm"], res[0]["step"]["ref_grad_norm"]
        assert abs(n0 - ref_n) <= 1e-5, f"grad_norm {n0} vs one-process {ref_n}."

    def test_val_loss_reduced(self, run):
        res = get(run)
        v0, v1, ref = res[0]["evaluate"]["val"], res[1]["evaluate"]["val"], res[0]["evaluate"]["ref_val"]
        assert v0 == v1 and abs(v0 - ref) <= 1e-6, (
            f"evaluate() should return the same number on both ranks: the mean over 2 x eval_batches windows, which a "
            f"one-process evaluate over 6 batches gives as {ref:.7f}; observed rank 0 {v0:.7f}, rank 1 {v1:.7f}. "
            f""
        )
        assert res[0]["evaluate"]["type"] == "float", "evaluate must return a Python float"

    def test_only_rank0_writes(self, run):
        res = get(run)
        io0, io1 = res[0]["io"], res[1]["io"]
        assert not io1["wrote_anything"], (
            f"rank 1 (not the master) created files under its own out_dir/log_dir: {io1['files']}. Only the master "
            f"writes logs and checkpoints."
        )
        need = {"ckpt/ckpt_000002.pt", "ckpt/ckpt_000004.pt", "ckpt/latest.pt", "logs/train.jsonl"}
        assert need <= set(io0["files"]), f"rank 0 should have written {sorted(need)}; observed {io0['files']}"
        assert [rec["step"] for rec in io0["log"]] == [0, 1, 2, 3], (
            f"rank 0's log should hold steps 0-3, once each; observed {[rec['step'] for rec in io0['log']]}"
        )

    def test_checkpoint_contents(self, run):
        res = get(run)
        io0 = res[0]["io"]
        assert not io0["ckpt_keys_with_module_prefix"] and io0["loads_into_plain_gpt"] is True, (
            f"checkpoint keys must come from the unwrapped model (no 'module.' prefix,; observed keys "
            f"{io0['ckpt_keys_with_module_prefix']}, loading into a plain GPT: {io0['loads_into_plain_gpt']}. "
            f""
        )
        assert io0["meta_world_size"] == 2, f"meta['world_size'] should be 2, observed {io0['meta_world_size']}"
        ls = io0["loader_state_ckpt"] or {}
        expected = [res[0]["io"]["loader_state"], res[1]["io"]["loader_state"]]
        assert ls.get("train_by_rank") == expected and ls.get("train") == expected[0], (
            f"latest.pt's loader_state should be {{'train': <rank 0's>, 'train_by_rank': [rank 0's, rank 1's]}} = "
            f"{{'train': {expected[0]}, 'train_by_rank': {expected}}}; observed {ls}."
        )

    def test_resume_on_two_processes(self, run):
        res = get(run)
        full = {rec["step"]: rec for rec in res[0]["io"]["log"]}
        resumed = res[0]["resume"]["log"]
        assert [rec["step"] for rec in resumed] == [2, 3], (
            f"resuming from ckpt_000002.pt with max_steps 4 should log steps 2 and 3; observed "
            f"{[rec['step'] for rec in resumed]}."
        )
        for rec in resumed:
            s = rec["step"]
            assert abs(rec["loss"] - full[s]["loss"]) <= 1e-6 and abs(rec.get("val_loss", 0) - full[s].get("val_loss", 0)) <= 1e-6, (
                f"step {s}: the resumed 2-process run gave loss {rec['loss']:.7f} (val {rec.get('val_loss')}), the "
                f"uninterrupted one {full[s]['loss']:.7f} (val {full[s].get('val_loss')})."
            )
        for r in (0, 1):
            assert res[r]["resume"]["loader_state"] == res[r]["io"]["loader_state"], (
                f"rank {r}: after the resumed run its train loader is at {res[r]['resume']['loader_state']}, after the "
                f"uninterrupted run at {res[r]['io']['loader_state']}: each rank must restore ITS OWN position "
                f"(loader_state['train_by_rank'][rank])."
            )

    def test_cleanup_leaves_no_process_group(self, run):
        res = get(run)
        for r in (0, 1):
            c = res[r]["cleanup"]
            assert c["initialized_after"] is False and c["second_call_ok"], (
                f"rank {r}: after cleanup_ddp() torch.distributed.is_initialized() should be False; observed "
                f"{c['initialized_after']}."
            )

    def test_wall_time(self, run):
        get(run)
        dt = run[1]
        print(f"torchrun with 2 processes took {dt:.1f} s")
        assert dt < TIMEOUT
