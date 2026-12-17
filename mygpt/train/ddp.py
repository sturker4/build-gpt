"""Module 14 — several processes training one model: setup, teardown, averaging, sharded loaders.

YOU write everything below the marker, including the ``class`` and ``def`` lines. This
docstring is the CONTRACT. DDPInfo, setup_ddp and cleanup_ddp are FROZEN;
all_reduce_mean and make_loaders are Module 14 additions your Trainer and the provided
launcher (mygpt_support/ddp_harness.py) call. notebook §4-§7 explain every rule below.

Always call torch.distributed through the module imported below as ``dist``
(``dist.init_process_group(...)``, ``dist.all_reduce(...)``): the tests replace these
attributes with stand-ins so they can run in one process. Call DataLoaderLite as
``data_loader.DataLoaderLite(...)`` (the module import keeps this file importable before
Module 10 is done).

-----------------------------------------------------------------------------------------
@dataclass class DDPInfo                                                       [Task 1]
    Fields, in this order:
        rank: int        this process's number among ALL processes, 0 .. world_size - 1
        local_rank: int  its number among the processes on THIS machine (= which GPU)
        world_size: int  how many processes in total
        device: str      "cpu", "cuda" or "cuda:<local_rank>"
        is_master: bool  True only for rank 0 (the one process that prints and writes files)
    Example: DDPInfo(1, 1, 2, "cpu", False)

setup_ddp(backend: str | None = None) -> DDPInfo                               [Task 1]
    Identifies this process and, when it was started by torchrun, starts the default
    process group. Inputs are the environment variables RANK, LOCAL_RANK and WORLD_SIZE
    (torchrun sets them, and MASTER_ADDR / MASTER_PORT, for every process it starts);
    "RANK" missing means a plain single process.
    Returns:
    - "RANK" not in os.environ (plain `python ...`, a notebook, pytest): ONE process,
      DDPInfo(0, 0, 1, device, True) with device "cuda" if CUDA is available, else
      "cpu" (never "mps"). No process group is started and no CUDA device
      is set.
    - otherwise: rank, local_rank and world_size from those variables (as ints), device
      "cuda:<local_rank>" if CUDA is available, else "cpu", is_master True only for
      rank 0; and the default process group has been started, once.
    Rules the tests check (they record the calls made through ``dist`` and torch.cuda):
    - backend of the group: `backend` when given; otherwise "nccl" with CUDA, "gloo"
      without;
    - with CUDA, the current CUDA device is set to cuda:<local_rank> BEFORE the group
      starts; without CUDA, no torch.cuda call is made;
    - setup_ddp does not seed any random generator (notebook §7: who seeds what).
    Example: under `torchrun --nproc_per_node 2` on a laptop, the second process gets
    DDPInfo(rank=1, local_rank=1, world_size=2, device="cpu", is_master=False).

cleanup_ddp() -> None                                                          [Task 2]
    Destroys the default process group if one exists; otherwise does nothing (it must not
    try to destroy a group that does not exist). So it is safe in a single process, where
    torch.distributed is unavailable, and when called twice. Afterwards
    dist.is_initialized() is False.

all_reduce_mean(x: torch.Tensor, world_size: int) -> torch.Tensor              [Task 3]
    The element-wise mean of `x` over all world_size processes; every process calls it
    with a tensor of the same shape and dtype and every process gets the same result.
    - world_size == 1: returns x unchanged, without touching torch.distributed (works
      with no process group, e.g. in a notebook).
    - otherwise: the communication goes through dist.all_reduce (the tests replace it
      with a stand-in that plays the other rank). x's contents may change; the returned
      tensor holds the mean.
    Example: with 2 processes holding tensor([1., 2.]) and tensor([3., 6.]), both get
    tensor([2., 4.]).

make_loaders(cfg, info: DDPInfo | None = None) -> tuple[DataLoaderLite, DataLoaderLite]
                                                                               [Task 4]
    Returns (train_loader, val_loader): two of your Module 10 DataLoaderLite objects over
    cfg.data_dir, splits "train" and "val", micro-batch cfg.B x cfg.T, each sharded for
    THIS process by its global rank among info.world_size processes (info None means
    rank 0 of 1; rank, not local_rank: notebook §7). `cfg` only needs data_dir, B and T.
    BOTH loaders have synchronized_shards True, even in the one-process path. This is
    the Module 14 correction to Module 10's upstream-compatible rollover; see loader.py's
    MODULE 14 TRANSITION contract. Constructors and state keys stay fixed.
    Example: with world_size 2, rank 1's first train batch starts at token B*T.

Allowed: os, dataclasses, torch, torch.distributed, your DataLoaderLite.
-----------------------------------------------------------------------------------------
"""

from __future__ import annotations

import os
from dataclasses import dataclass

import torch
import torch.distributed as dist

from mygpt.data import loader as data_loader

# Write your code below this line.
@dataclass
class DDPInfo:
    rank: int
    local_rank: int
    world_size: int
    device: str
    is_master: bool

def setup_ddp(backend: str | None = None):
  has_cuda = torch.cuda.is_available()
  if "RANK" not in os.environ:
        device = "cuda" if has_cuda else "cpu"
        return DDPInfo(0, 0, 1, device, True)
  rank = int(os.environ["RANK"])
  local_rank = int(os.environ["LOCAL_RANK"])
  world_size = int(os.environ["WORLD_SIZE"])

  if has_cuda:
       device = f"cuda:{local_rank}"
       torch.cuda.set_device(local_rank)  # before the group starts
  else:
       device = "cpu"

  if backend is None:
       backend = "nccl" if has_cuda else "gloo"
  dist.init_process_group(backend=backend)

  return DDPInfo(rank, local_rank, world_size, device, rank == 0)


def cleanup_ddp() -> None:
    # Disconnect, but only if a connection exists.
    if dist.is_available() and dist.is_initialized():
        dist.destroy_process_group()


def all_reduce_mean(x: torch.Tensor, world_size: int) -> torch.Tensor:
    # One process: the mean over one value is the value itself.
    if world_size == 1:
        return x

    # Replace x, in every process, with the sum over all processes.
    dist.all_reduce(x, op=dist.ReduceOp.SUM)
    return x / world_size


def make_loaders(cfg, info=None):
  rank = 0 if info is None else info.rank
  world_size = 1 if info is None else info.world_size
  train_loader = data_loader.DataLoaderLite(cfg.data_dir, "train", cfg.B, cfg.T, rank, world_size)
  val_loader = data_loader.DataLoaderLite(cfg.data_dir, "val", cfg.B, cfg.T, rank, world_size)
  train_loader.synchronized_shards = True
  val_loader.synchronized_shards = True
  return train_loader, val_loader
