"""Module 14 single-process tests for mygpt/train/ddp.py and the Module 14 additions to
mygpt/train/loop.py (Tasks 1-8). CPU, no torchrun, a few seconds in total.

The two-process tests (real torchrun, gloo) are in test_m14_torchrun.py, marker `ddp`.

Where the expected values come from:
1. Hand-worked examples in the test bodies: environment variables -> DDPInfo fields, the
   element-wise mean of two or four tensors, the first window each rank's loader reads
   (token values = their positions, so a window starting at token 32 starts with 32).
2. Stand-ins for torch.distributed, so one process can play "rank 1 of 2":
   - init_process_group / set_device recorders (no group is started);
   - an all_reduce that adds a known "other rank" tensor (SUM) or averages with it (AVG),
     so the expected mean is known exactly;
   - all_gather_object that fills the list with this rank's object and a fixed state for
     the other rank;
   - FakeDDP, a wrapper that behaves like DistributedDataParallel where it matters here:
     it holds the model as the submodule `module` (so its state_dict keys start with
     "module."), forwards calls, does NOT forward other attributes (so
     wrapper.configure_optimizers raises AttributeError, as with the real DDP), and records
     require_backward_grad_sync at every forward.
3. Comparisons with your own one-process Trainer (ddp=None) on the same weights and the
   same batches: with the stand-in all_reduce adding "loss + 1" for the other rank, the
   expected logged loss is exactly the one-process loss + 0.5.
4. Two real one-process gloo groups (tcp://127.0.0.1, world_size 1) for setup_ddp and
   cleanup_ddp: these need no second process.

Learner names are fetched inside the tests. A missing Module 09, 10 or 11 piece fails with
a "Module NN is a prerequisite" message.
"""

from __future__ import annotations

import dataclasses
import importlib
import random
import socket
import struct
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
import torch.distributed as dist

from mygpt_support.testing import learner_attr

MODEL = dict(block_size=16, vocab_size=64, n_layer=2, n_head=2, n_embd=32)

_PREREQ = {"M09": "09_gpt2_model", "M10": "10_data_pipeline", "M11": "11_training_loop"}


def _require(module_path, name, tag):
    try:
        return learner_attr(module_path, name, tag)
    except (NotImplementedError, ImportError):
        d, f = _PREREQ[tag], module_path.replace(".", "/") + ".py"
        raise NotImplementedError(
            f"M14: Module {tag[1:]} is a prerequisite: {f} must define {name}. Finish it first "
            f"(uv run pytest modules/{d} -q)."
        ) from None


def m14(name):
    return learner_attr("mygpt.train.ddp", name, "M14")


def loop_module():
    _require("mygpt.model.gpt", "GPT", "M09")
    _require("mygpt.data.loader", "DataLoaderLite", "M10")
    _require("mygpt.train.config", "TrainConfig", "M11")
    _require("mygpt.train.loop", "Trainer", "M11")
    return importlib.import_module("mygpt.train.loop")


def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


@pytest.fixture
def no_group():
    """Make sure no process group leaks into or out of a test."""
    if dist.is_initialized():
        dist.destroy_process_group()
    yield
    if dist.is_initialized():
        dist.destroy_process_group()


@pytest.fixture
def torchrun_env(monkeypatch):
    """Clear the variables torchrun sets; tests set the ones they need."""
    for k in ("RANK", "LOCAL_RANK", "WORLD_SIZE", "MASTER_ADDR", "MASTER_PORT", "LOCAL_WORLD_SIZE"):
        monkeypatch.delenv(k, raising=False)
    return monkeypatch


@pytest.fixture
def recorder(monkeypatch):
    """Replace dist.init_process_group and torch.cuda.set_device with recorders (no group is started)."""
    calls = []

    def fake_init(*args, **kwargs):
        backend = kwargs.get("backend", args[0] if args else None)
        calls.append(("init", backend))

    def fake_set_device(dev):
        calls.append(("set_device", str(torch.device(dev)) if not isinstance(dev, int) else f"cuda:{dev}"))

    monkeypatch.setattr(dist, "init_process_group", fake_init)
    monkeypatch.setattr(torch.cuda, "set_device", fake_set_device)
    return calls


# ── data, configs, trainers ───────────────────────────────────────────────────────────


def bin_bytes(tokens):
    """llm.c token file: int32[256] header [20240520, 1, n, 0...] then uint16 tokens."""
    tokens = np.asarray(tokens, dtype=np.int64)
    return struct.pack("<256i", 20240520, 1, len(tokens), *([0] * 253)) + tokens.astype("<u2").tobytes()


def counting_data(d: Path) -> Path:
    """Train tokens 0..399 and val tokens 1000..1399: a token's value tells its position."""
    d.mkdir(parents=True, exist_ok=True)
    (d / "cnt_train_000000.bin").write_bytes(bin_bytes(np.arange(400)))
    (d / "cnt_val_000000.bin").write_bytes(bin_bytes(1000 + np.arange(400)))
    return d


def random_data(d: Path) -> Path:
    d.mkdir(parents=True, exist_ok=True)
    (d / "syn_train_000000.bin").write_bytes(bin_bytes(np.random.default_rng(1).integers(0, 64, 4000)))
    (d / "syn_val_000000.bin").write_bytes(bin_bytes(np.random.default_rng(2).integers(0, 64, 2000)))
    return d


def make_cfg(tmp_path, **kw):
    TrainConfig = _require("mygpt.train.config", "TrainConfig", "M11")
    GPTConfig = _require("mygpt.model.gpt", "GPTConfig", "M09")
    args = dict(B=2, T=16, total_batch_size=128, max_steps=2, warmup_steps=0, max_lr=1e-3, min_lr=1e-3,
                weight_decay=0.1, betas=(0.9, 0.95), grad_clip=1.0, eval_interval=0, eval_batches=3,
                log_interval=0, ckpt_interval=0, seed=0, dtype="float32", compile=False, device="cpu")
    args.update(kw)
    data = tmp_path / "data"
    if not data.exists():
        random_data(data)
    return TrainConfig(model=GPTConfig(**MODEL, dropout=0.0, bias=True), data_dir=str(data),
                       out_dir=str(tmp_path / "ckpt"), log_dir=str(tmp_path / "logs"), **args)


def make_trainer(cfg, ddp=None, seed=0):
    """Trainer on unsharded loaders (in one process every 'rank' may read the same data)."""
    lm = loop_module()
    GPT = _require("mygpt.model.gpt", "GPT", "M09")
    Loader = _require("mygpt.data.loader", "DataLoaderLite", "M10")
    torch.manual_seed(seed)
    model = GPT(cfg.model)
    return lm.Trainer(cfg, model, Loader(cfg.data_dir, "train", cfg.B, cfg.T),
                      Loader(cfg.data_dir, "val", cfg.B, cfg.T), ddp)


def info(rank=1, world_size=2, local_rank=None):
    return SimpleNamespace(rank=rank, local_rank=rank if local_rank is None else local_rank,
                           world_size=world_size, device="cpu", is_master=rank == 0)


class FakeDDP(torch.nn.Module):
    """Stand-in for DistributedDataParallel (see the module docstring)."""

    instances: list = []

    def __init__(self, module, device_ids=None, **kwargs):
        super().__init__()
        self.module = module
        self.device_ids = device_ids
        self.kwargs = kwargs
        self.require_backward_grad_sync = True
        self.flags = []
        FakeDDP.instances.append(self)

    def forward(self, *args, **kwargs):
        self.flags.append(self.require_backward_grad_sync)
        return self.module(*args, **kwargs)


OTHER_STATE = {"shard_index": 0, "position": 96}


@pytest.fixture
def fake_group(monkeypatch):
    """One process plays a rank of a 2-process group: see the module docstring, item 2."""
    lm = importlib.import_module("mygpt.train.loop")
    FakeDDP.instances = []
    log = {"all_reduce": [], "gather": [], "rank": 1}

    def fake_all_reduce(t, op=dist.ReduceOp.SUM, group=None, async_op=False):
        log["all_reduce"].append((tuple(t.shape), str(op)))
        other = t.detach().clone() + 1.0          # the other rank holds this rank's value + 1
        if op == dist.ReduceOp.SUM:
            t.add_(other)
        elif op == dist.ReduceOp.AVG:
            t.add_(other).div_(2)
        else:
            raise AssertionError(f"this test's stand-in all_reduce supports SUM and AVG, got {op}")

    def fake_gather(object_list, obj, group=None):
        log["gather"].append(obj)
        assert len(object_list) == 2, f"all_gather_object needs a list of world_size = 2 slots, got {len(object_list)}"
        object_list[log["rank"]] = obj
        if isinstance(obj, dict) and "rng" in obj:
            object_list[1 - log["rank"]] = {"train": dict(OTHER_STATE), "rng": obj["rng"]}
        else:
            object_list[1 - log["rank"]] = dict(OTHER_STATE)

    monkeypatch.setattr(dist, "is_initialized", lambda: True)
    monkeypatch.setattr(dist, "is_available", lambda: True)
    monkeypatch.setattr(dist, "all_reduce", fake_all_reduce)
    monkeypatch.setattr(dist, "all_gather_object", fake_gather)
    monkeypatch.setattr(lm, "DDP", FakeDDP)
    return log


# ── Task 1 ────────────────────────────────────────────────────────────────────────────


class TestSetupDDP:
    def test_ddpinfo_dataclass(self):
        DDPInfo = m14("DDPInfo")
        assert dataclasses.is_dataclass(DDPInfo), f"DDPInfo must be a @dataclass."
        names = [f.name for f in dataclasses.fields(DDPInfo)]
        assert names == ["rank", "local_rank", "world_size", "device", "is_master"], (
            f"DDPInfo fields must be, in order, rank, local_rank, world_size, device, is_master; observed {names}"
        )
        d = DDPInfo(1, 1, 2, "cpu", False)
        assert (d.rank, d.world_size, d.is_master) == (1, 2, False)

    def test_single_process_defaults(self, torchrun_env, recorder, monkeypatch, no_group):
        monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
        d = m14("setup_ddp")()
        got = (d.rank, d.local_rank, d.world_size, d.device, d.is_master)
        assert got == (0, 0, 1, "cpu", True), (
            f"without RANK in the environment (no torchrun): expected rank 0, local_rank 0, world_size 1, device "
            f"'cpu', is_master True; observed {got}."
        )
        assert recorder == [] and not dist.is_initialized(), (
            f"one process needs no process group: setup_ddp must not call init_process_group or set_device; "
            f"observed calls {recorder}."
        )

    def test_single_process_picks_cuda_when_present(self, torchrun_env, recorder, monkeypatch, no_group):
        monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
        d = m14("setup_ddp")()
        assert d.device in ("cuda", "cuda:0") and d.world_size == 1 and not any(c[0] == "init" for c in recorder), (
            f"one process on a CUDA machine: device 'cuda', no process group; observed device {d.device!r}, "
            f"calls {recorder}."
        )

    def test_reads_torchrun_variables_cpu(self, torchrun_env, recorder, monkeypatch):
        monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
        torchrun_env.setenv("RANK", "3")
        torchrun_env.setenv("LOCAL_RANK", "1")
        torchrun_env.setenv("WORLD_SIZE", "4")
        d = m14("setup_ddp")()
        got = (d.rank, d.local_rank, d.world_size, d.device, d.is_master)
        assert got == (3, 1, 4, "cpu", False), (
            f"RANK=3, LOCAL_RANK=1, WORLD_SIZE=4 (process 3 of 4: the second process on the second machine), no CUDA: "
            f"expected (3, 1, 4, 'cpu', False); observed {got}. Values from os.environ are strings. "
            f""
        )
        assert recorder == [("init", "gloo")], (
            f"on a machine without CUDA, setup_ddp should call dist.init_process_group once with backend 'gloo' "
            f"and never torch.cuda.set_device; observed calls {recorder}. (Call it as dist.init_process_group: the "
            f"test replaces that attribute.)"
        )

    def test_explicit_backend_wins(self, torchrun_env, recorder, monkeypatch):
        monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
        for k, v in (("RANK", "0"), ("LOCAL_RANK", "0"), ("WORLD_SIZE", "2")):
            torchrun_env.setenv(k, v)
        d = m14("setup_ddp")(backend="mpi")
        assert recorder == [("init", "mpi")] and d.is_master, (
            f"setup_ddp(backend='mpi') must pass that backend to init_process_group; observed calls {recorder}. "
            f""
        )

    def test_cuda_device_and_nccl(self, torchrun_env, recorder, monkeypatch):
        monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
        for k, v in (("RANK", "5"), ("LOCAL_RANK", "1"), ("WORLD_SIZE", "8")):
            torchrun_env.setenv(k, v)
        d = m14("setup_ddp")()
        assert d.device == "cuda:1", f"LOCAL_RANK=1 on a CUDA machine: device should be 'cuda:1', observed {d.device!r}"
        assert recorder == [("set_device", "cuda:1"), ("init", "nccl")], (
            f"on CUDA: torch.cuda.set_device(<this process's GPU>) first, then init_process_group with backend "
            f"'nccl'; observed calls in order {recorder}."
        )

    @pytest.mark.ddp
    def test_real_one_process_group(self, torchrun_env, monkeypatch, no_group):
        monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
        for k, v in (("RANK", "0"), ("LOCAL_RANK", "0"), ("WORLD_SIZE", "1"), ("MASTER_ADDR", "127.0.0.1"),
                     ("MASTER_PORT", str(free_port()))):
            torchrun_env.setenv(k, v)
        d = m14("setup_ddp")()
        assert dist.is_initialized() and dist.get_backend() == "gloo" and dist.get_world_size() == 1, (
            f"with torchrun's variables for a 1-process run, setup_ddp should start a real gloo group; "
            f"observed is_initialized()={dist.is_initialized()}."
        )
        assert (d.rank, d.world_size, d.is_master) == (0, 1, True)


# ── Task 2 ────────────────────────────────────────────────────────────────────────────


class TestCleanupDDP:
    def test_no_group_is_a_no_op(self, monkeypatch, no_group):
        def boom(*a, **k):
            raise AssertionError("destroy_process_group called although no group exists")

        monkeypatch.setattr(dist, "destroy_process_group", boom)
        cleanup = m14("cleanup_ddp")
        cleanup()
        cleanup()  # twice is fine too

    @pytest.mark.ddp
    def test_destroys_a_real_group(self, no_group):
        dist.init_process_group("gloo", init_method=f"tcp://127.0.0.1:{free_port()}", rank=0, world_size=1)
        assert dist.is_initialized()
        cleanup = m14("cleanup_ddp")
        cleanup()
        assert not dist.is_initialized(), (
            f"after cleanup_ddp() a process group must no longer exist (dist.is_initialized() False). "
            f""
        )
        cleanup()  # and a second call does not fail (destroy_process_group alone would)
        dist.init_process_group("gloo", init_method=f"tcp://127.0.0.1:{free_port()}", rank=0, world_size=1)
        assert dist.is_initialized(), "a new group can be started after cleanup"


# ── Task 3 ────────────────────────────────────────────────────────────────────────────


class TestAllReduceMean:
    def test_one_process_needs_no_group(self, monkeypatch, no_group):
        def boom(*a, **k):
            raise AssertionError("dist.all_reduce called with world_size 1")

        monkeypatch.setattr(dist, "all_reduce", boom)
        x = torch.tensor([1.0, 2.0])
        out = m14("all_reduce_mean")(x, 1)
        assert torch.equal(out, torch.tensor([1.0, 2.0])), f"world_size 1: the mean is x itself; observed {out}"

    @pytest.mark.parametrize("op_supported", ["SUM", "AVG"])
    def test_mean_of_two(self, monkeypatch, op_supported):
        other = torch.tensor([3.0, 6.0, 11.0])
        seen = []

        def fake_all_reduce(t, op=dist.ReduceOp.SUM, group=None, async_op=False):
            seen.append(str(op))
            if op == dist.ReduceOp.SUM:
                t.add_(other)
            elif op == dist.ReduceOp.AVG:
                t.add_(other).div_(2)
            else:
                raise AssertionError(f"unexpected op {op}")

        monkeypatch.setattr(dist, "all_reduce", fake_all_reduce)
        out = m14("all_reduce_mean")(torch.tensor([1.0, 2.0, 3.0]), 2)
        assert torch.allclose(out, torch.tensor([2.0, 4.0, 7.0])), (
            f"this process holds [1, 2, 3], the other [3, 6, 11]: the mean is [2, 4, 7]; observed {out} "
            f"(all_reduce called with {seen}). A SUM alone gives [4, 8, 14]."
        )
        assert len(seen) == 1, f"one all_reduce call is enough; observed {len(seen)}"

    def test_mean_of_four(self, monkeypatch):
        def fake_all_reduce(t, op=dist.ReduceOp.SUM, group=None, async_op=False):
            others = torch.tensor([10.0])            # the other three ranks together
            if op == dist.ReduceOp.SUM:
                t.add_(others)
            elif op == dist.ReduceOp.AVG:
                t.add_(others).div_(4)

        monkeypatch.setattr(dist, "all_reduce", fake_all_reduce)
        out = m14("all_reduce_mean")(torch.tensor([2.0]), 4)
        assert out.item() == pytest.approx(3.0), (
            f"4 processes whose values sum to 2 + 10 = 12: mean 3; observed {out.item()}. Divide by world_size, not 2. "
            f""
        )


# ── Task 4 ────────────────────────────────────────────────────────────────────────────


class TestMakeLoaders:
    def test_rank_and_world_size(self, tmp_path):
        _require("mygpt.data.loader", "DataLoaderLite", "M10")
        cfg = SimpleNamespace(data_dir=str(counting_data(tmp_path / "d")), B=2, T=4)
        out = m14("make_loaders")(cfg, info(rank=3, world_size=4, local_rank=1))
        assert isinstance(out, tuple) and len(out) == 2, f"make_loaders returns (train_loader, val_loader); got {out!r}"
        train, val = out
        firsts = [int(train.next_batch()[0][0, 0]) for _ in range(2)]
        assert firsts == [24, 56], (
            f"rank 3 of 4 (local_rank 1), B*T = 8: its train batches should start at tokens 3*8 = 24 and "
            f"24 + 8*4 = 56; observed {firsts}. Starting at 8 means local_rank was used instead of rank; at 0 or 8 "
            f"with steps of 8, the loader was not sharded."
        )
        vfirst = int(val.next_batch()[0][0, 0])
        assert vfirst == 1024, f"the val loader is sharded too: rank 3 starts at val token 1000 + 24; observed {vfirst}"

    def test_none_means_one_process(self, tmp_path):
        _require("mygpt.data.loader", "DataLoaderLite", "M10")
        cfg = SimpleNamespace(data_dir=str(counting_data(tmp_path / "d")), B=2, T=4)
        train, val = m14("make_loaders")(cfg, None)
        x, y = train.next_batch()
        assert x.tolist() == [[0, 1, 2, 3], [4, 5, 6, 7]] and int(train.next_batch()[0][0, 0]) == 8, (
            f"info=None means rank 0 of 1: batches at tokens 0, 8, ...; observed first batch {x.tolist()}"
        )
        assert int(val.next_batch()[0][0, 0]) == 1000


# ── Task 5 ────────────────────────────────────────────────────────────────────────────


class TestTrainerWrap:
    def test_no_wrap_without_a_group(self, tmp_path, no_group):
        cfg = make_cfg(tmp_path)
        for ddp in (None, info(rank=0, world_size=1), info(rank=1, world_size=2)):
            tr = make_trainer(cfg, ddp)
            assert getattr(tr, "distributed", None) is False and tr.model is tr.raw_model, (
                f"ddp={ddp}: with no process group (or one process), trainer.distributed must be False and "
                f"trainer.model the plain model; observed distributed={getattr(tr, 'distributed', 'missing')}, "
                f"model {type(tr.model).__name__}."
            )

    def test_wraps_and_keeps_raw_model(self, tmp_path, fake_group):
        cfg = make_cfg(tmp_path)
        GPT = _require("mygpt.model.gpt", "GPT", "M09")
        tr = make_trainer(cfg, info(rank=1, world_size=2))
        assert getattr(tr, "distributed", None) is True, (
            f"world_size 2 and a process group: trainer.distributed must be True."
        )
        assert len(FakeDDP.instances) == 1 and tr.model is FakeDDP.instances[0], (
            f"trainer.model must be the DDP wrapper (created once, with the name DDP from mygpt/train/loop.py); "
            f"observed {type(tr.model).__name__}, {len(FakeDDP.instances)} wrapper(s)."
        )
        w = FakeDDP.instances[0]
        assert type(tr.raw_model) is GPT and w.module is tr.raw_model, (
            f"trainer.raw_model must be your plain GPT and the wrapper's .module; observed raw_model "
            f"{type(tr.raw_model).__name__}, wrapper.module {type(w.module).__name__}."
        )
        assert w.device_ids is None and not w.kwargs, (
            f"on the CPU, DDP(model) takes no device_ids; observed device_ids={w.device_ids}, extra {w.kwargs}. "
            f""
        )
        opt_ids = [id(p) for g in tr.optimizer.param_groups for p in g["params"]]
        assert sorted(opt_ids) == sorted(id(p) for p in tr.raw_model.parameters()) and len(tr.optimizer.param_groups) == 2, (
            f"the optimizer must come from raw_model.configure_optimizers (2 groups over the plain model's "
            f"parameters)."
        )
        assert tr.grad_accum == 2, f"128 tokens / (2*16*2 processes) = 2 micro-steps; observed {tr.grad_accum}"

    def test_forward_passes_go_through_the_wrapper(self, tmp_path, fake_group):
        tr = make_trainer(make_cfg(tmp_path), info(rank=1, world_size=2))
        tr.train_step()
        tr.evaluate()
        n = len(FakeDDP.instances[0].flags)
        assert n == 2 + 3, (
            f"one train_step (grad_accum 2) and one evaluate (eval_batches 3) should call the wrapper 5 times; "
            f"observed {n}."
        )


# ── Task 6 ────────────────────────────────────────────────────────────────────────────


class TestTrainStepDDP:
    def test_sync_flag_on_the_wrapper(self, tmp_path, fake_group):
        tr = make_trainer(make_cfg(tmp_path, total_batch_size=256), info(rank=1, world_size=2))
        tr.train_step()
        flags = FakeDDP.instances[0].flags
        assert flags == [False, False, False, True], (
            f"grad_accum 4: the wrapper's require_backward_grad_sync must be False, False, False, True at the four "
            f"forwards (gradients averaged once, on the last micro-step); observed {flags}."
        )

    def test_logged_loss_is_averaged_over_ranks(self, tmp_path, fake_group):
        cfg = make_cfg(tmp_path)
        ref = make_trainer(dataclasses.replace(cfg, total_batch_size=64), None).train_step()  # same 2 batches, 1 process
        fake_group["all_reduce"].clear()
        out = make_trainer(cfg, info(rank=1, world_size=2)).train_step()
        assert fake_group["all_reduce"], (
            f"train_step on 2 processes must average the logged loss with an all-reduce (via all_reduce_mean); "
            f"none was called."
        )
        assert out["loss"] == pytest.approx(ref["loss"] + 0.5, abs=1e-6), (
            f"this process's loss is {ref['loss']:.6f} (same batches in one process) and the stand-in other rank's is "
            f"that + 1, so the logged loss should be the mean, {ref['loss'] + 0.5:.6f}; observed {out['loss']:.6f}. "
            f""
        )
        assert isinstance(out["loss"], float)
        assert out["grad_norm"] == pytest.approx(ref["grad_norm"], rel=1e-5) and out["lr"] == ref["lr"]


# ── Task 7 ────────────────────────────────────────────────────────────────────────────


class TestEvaluateDDP:
    def test_val_loss_averaged_over_ranks(self, tmp_path, fake_group):
        cfg = make_cfg(tmp_path)
        ref = make_trainer(cfg, None).evaluate()
        fake_group["all_reduce"].clear()
        val = make_trainer(cfg, info(rank=1, world_size=2)).evaluate()
        assert isinstance(val, float), f"evaluate returns a Python float, observed {type(val).__name__}"
        assert val == pytest.approx(ref + 0.5, abs=1e-6), (
            f"this process's val loss is {ref:.6f} and the stand-in other rank's is that + 1, so evaluate should "
            f"return {ref + 0.5:.6f}; observed {val:.6f} (all_reduce calls: {fake_group['all_reduce']}). "
            f""
        )


# ── Task 8 ────────────────────────────────────────────────────────────────────────────


class TestCheckpointDDP:
    def _master_run(self, tmp_path, fake_group):
        fake_group["rank"] = 0
        cfg = make_cfg(tmp_path, max_steps=2, ckpt_interval=1)
        tr = make_trainer(cfg, info(rank=0, world_size=2))
        tr.train()
        return cfg, tr

    def test_master_checkpoint(self, tmp_path, fake_group):
        cfg, tr = self._master_run(tmp_path, fake_group)
        assert len(fake_group["gather"]) == 2, (
            f"2 checkpoints (steps 1 and 2) need 2 all_gather_object calls; observed {len(fake_group['gather'])}. "
            f""
        )
        ck = torch.load(Path(cfg.out_dir) / "latest.pt", map_location="cpu", weights_only=False)
        bad = [k for k in ck["model"] if k.startswith("module.")]
        assert not bad, (
            f"checkpoint keys must be the plain model's (save raw_model); observed {bad[:2]}... "
            f""
        )
        assert ck["meta"]["world_size"] == 2 and {"time", "torch_version"} <= set(ck["meta"]), (
            f"meta must record world_size 2 (and keep time, git_sha, torch_version); observed {ck['meta']}"
        )
        own = tr.train_loader.state_dict()
        assert ck["loader_state"] == {"train": own, "train_by_rank": [own, OTHER_STATE]}, (
            f"loader_state should be {{'train': rank 0's, 'train_by_rank': [rank 0's, rank 1's]}} = "
            f"{{'train': {own}, 'train_by_rank': {[own, OTHER_STATE]}}}; observed {ck['loader_state']}. "
            f""
        )

    def test_non_master_gathers_but_writes_nothing(self, tmp_path, fake_group):
        cfg = make_cfg(tmp_path, max_steps=2, ckpt_interval=1)
        make_trainer(cfg, info(rank=1, world_size=2)).train()
        assert len(fake_group["gather"]) == 2, (
            f"rank 1 must take part in all_gather_object at both checkpoint steps (else rank 0 waits forever); "
            f"observed {len(fake_group['gather'])} calls."
        )
        assert not Path(cfg.out_dir).exists() and not Path(cfg.log_dir).exists(), (
            f"rank 1 must not create the log or checkpoint folders."
        )

    def test_resume_restores_own_rank_position(self, tmp_path, fake_group):
        cfg, _ = self._master_run(tmp_path, fake_group)
        fake_group["rank"] = 1
        cfg1 = dataclasses.replace(cfg, max_steps=1, out_dir=str(tmp_path / "r1"), log_dir=str(tmp_path / "r1l"))
        tr = make_trainer(cfg1, info(rank=1, world_size=2), seed=5)
        tr.train(resume_from=str(Path(cfg.out_dir) / "ckpt_000001.pt"))
        assert tr.step == 1 and tr.train_loader.state_dict() == OTHER_STATE, (
            f"rank 1 resuming from a 2-process checkpoint must restore loader_state['train_by_rank'][1] = "
            f"{OTHER_STATE}; observed step {tr.step}, loader {tr.train_loader.state_dict()}."
        )

    def test_resume_with_other_world_size_refused(self, tmp_path, fake_group, monkeypatch):
        no_ddp = make_cfg(tmp_path, max_steps=1, ckpt_interval=1)
        monkeypatch.setattr(dist, "is_initialized", lambda: False)
        make_trainer(no_ddp, None).train()                                   # a one-process checkpoint
        ck = torch.load(Path(no_ddp.out_dir) / "latest.pt", map_location="cpu", weights_only=False)
        assert "train_by_rank" not in ck["loader_state"] and ck["meta"]["world_size"] == 1, (
            f"a one-process checkpoint keeps Module 11's loader_state {{'train': ...}} and meta world_size 1; "
            f"observed {ck['loader_state']}, {ck['meta']}"
        )
        monkeypatch.setattr(dist, "is_initialized", lambda: True)
        tr = make_trainer(dataclasses.replace(no_ddp, out_dir=str(tmp_path / "x")), info(rank=1, world_size=2))
        with pytest.raises(ValueError):
            tr.train(resume_from=str(Path(no_ddp.out_dir) / "latest.pt"))


class TestSynchronizedShards:
    def test_boundary_rounds_are_disjoint(self, tmp_path):
        _require("mygpt.data.loader", "DataLoaderLite", "M10")
        d = tmp_path / "d"
        d.mkdir()
        # Shard 0 holds two complete 16-input rounds and a seven-token tail.
        # Shard 1 holds one complete round and a three-token tail.
        for split in ("train", "val"):
            (d / f"x_{split}_000000.bin").write_bytes(bin_bytes(np.arange(40)))
            (d / f"x_{split}_000001.bin").write_bytes(bin_bytes(np.arange(100, 120)))
        cfg = SimpleNamespace(data_dir=str(d), B=2, T=4)
        pairs = [m14("make_loaders")(cfg, info(rank=r, world_size=2)) for r in (0, 1)]
        for which in (0, 1):
            loaders = [pair[which] for pair in pairs]
            starts = [[], []]
            for _ in range(7):
                xs = [loader.next_batch()[0] for loader in loaders]
                assert not set(xs[0].flatten().tolist()) & set(xs[1].flatten().tolist()), (
                    "same training round reused input positions across ranks at a shard boundary"
                )
                for r, x in enumerate(xs):
                    starts[r].append(x[0, 0].item())
                assert loaders[0].state_dict()["shard_index"] == loaders[1].state_dict()["shard_index"], (
                    "all ranks must move to the next shard on the same call"
                )
            assert starts == [[0, 16, 100, 0, 16, 100, 0], [8, 24, 108, 8, 24, 108, 8]]
            state = loaders[1].state_dict()
            fresh = m14("make_loaders")(cfg, info(rank=1, world_size=2))[which]
            fresh.load_state_dict(state)
            assert torch.equal(fresh.next_batch()[0], loaders[1].next_batch()[0])

    def test_incomplete_global_round_refused(self, tmp_path):
        _require("mygpt.data.loader", "DataLoaderLite", "M10")
        d = tmp_path / "d"
        d.mkdir()
        for split in ("train", "val"):
            (d / f"x_{split}_000000.bin").write_bytes(bin_bytes(np.arange(16)))
        cfg = SimpleNamespace(data_dir=str(d), B=2, T=4)
        for r in (0, 1):
            with pytest.raises(ValueError, match="round|small|tokens"):
                loaders = m14("make_loaders")(cfg, info(rank=r, world_size=2))
                loaders[0].next_batch()



class TestCheckpointTopology:
    def test_rng_state_by_rank_saved_and_missing_refused(self, tmp_path, fake_group):
        cfg, tr = TestCheckpointDDP()._master_run(tmp_path, fake_group)
        path = Path(cfg.out_dir) / "latest.pt"
        ck = torch.load(path, map_location="cpu", weights_only=False)
        assert len(ck.get("rng_by_rank", [])) == 2, "DDP checkpoints must save every rank's RNG state"
        assert all(set(state) == {"torch", "cuda", "numpy", "python"} for state in ck["rng_by_rank"])
        del ck["rng_by_rank"]
        torch.save(ck, path)
        with pytest.raises(ValueError, match="RNG|rng|process"):
            tr.train(resume_from=path)

    def test_resume_restores_complete_rng_for_selected_rank(self, tmp_path, fake_group):
        cfg, _ = TestCheckpointDDP()._master_run(tmp_path, fake_group)
        path = Path(cfg.out_dir) / "ckpt_000001.pt"
        ck = torch.load(path, map_location="cpu", weights_only=False)
        distinct = {"torch": torch.Generator().manual_seed(99).get_state(), "cuda": [],
                    "numpy": np.random.RandomState(99).get_state(), "python": random.Random(99).getstate()}
        ck["rng_by_rank"][1] = distinct
        torch.save(ck, path)
        fake_group["rank"] = 1
        tr = make_trainer(dataclasses.replace(cfg, max_steps=1), info(rank=1, world_size=2), seed=123)
        tr.train(resume_from=path)
        assert torch.equal(torch.get_rng_state(), distinct["torch"]), "resume reused rank 0 torch RNG"
        got = np.random.get_state()
        assert got[0] == distinct["numpy"][0] and np.array_equal(got[1], distinct["numpy"][1]) and got[2:] == distinct["numpy"][2:]
        assert random.getstate() == distinct["python"], "resume reused rank 0 Python RNG"

    def test_distributed_checkpoint_refused_by_single_process(self, tmp_path, fake_group, monkeypatch):
        cfg, _ = TestCheckpointDDP()._master_run(tmp_path, fake_group)
        monkeypatch.setattr(dist, "is_initialized", lambda: False)
        tr = make_trainer(cfg, None)
        with pytest.raises(ValueError, match="world_size|process"):
            tr.train(resume_from=Path(cfg.out_dir) / "latest.pt")
