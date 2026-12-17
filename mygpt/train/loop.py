"""Module 11 — the Trainer: one optimizer step, evaluation, and the main training loop.

YOU write the class ``Trainer`` below the marker, including the ``class``/``def`` lines.
It grows over Tasks 2-9 (each piece below is tagged with its task). This docstring is the
CONTRACT; the signatures are FROZEN because Module 12 adds mixed precision
to this loop, Module 14 runs it on several GPUs and Module 15 runs it for 19,073 steps.

The imports below bring in the MODULES ``schedule`` and ``checkpoint`` (not the names), so
this file imports cleanly before you have written them: call ``schedule.get_lr(...)``
(Task 4) and ``checkpoint.save_checkpoint(...)`` etc. (Task 9). Module 12 adds the module
``precision`` the same way: ``precision.autocast_ctx(...)``.

-----------------------------------------------------------------------------------------
class Trainer

  __init__(self, cfg: TrainConfig, model: GPT, train_loader: DataLoaderLite,
           val_loader: DataLoaderLite, ddp: DDPInfo | None = None)              [Task 2, 5]
      Stores these attributes (the tests read them):
        cfg, model, train_loader, val_loader, ddp
        world_size  ddp.world_size if ddp is given, else 1
        is_master   ddp.is_master if ddp is given, else True  (only the master writes files)
        device      ddp.device if ddp is given; else cfg.device, where "auto" means "cuda"
                    if CUDA is available, else "cpu" (never "mps")
        grad_accum  micro-steps per optimizer step, an int: how many micro-batches of
                    B * T tokens each of the world_size processes runs so that one
                    optimizer step covers cfg.total_batch_size tokens (Task 5; until then
                    it may simply be 1). Example: total_batch_size 1024, B 8, T 64, one
                    process -> 2 (notebook §8 has a table). If the tokens do not divide
                    evenly, raise ValueError naming the numbers.
        optimizer   the AdamW optimizer made by your Module 09 configure_optimizers, with
                    cfg's weight_decay and betas, starting learning rate cfg.max_lr, and
                    the device type ("cuda" or "cpu") of `device`
        step        0: the index of the next optimizer step to take
      The model is on `device` before the optimizer is built. The model is built (and
      torch seeded) by the caller. A DDPInfo-like object only needs the attributes rank,
      local_rank, world_size, device, is_master (Module 14 creates real ones; tests pass a
      SimpleNamespace). Do not touch torch.distributed here.

  train_step(self) -> dict                                                [Tasks 2-6]
      Takes ONE optimizer step, number self.step, then increments self.step.
      Rules the tests check:
        - the model is in training mode during the step;
        - gradients are cleared at the START of the step, not the end, so after it returns
          each parameter's .grad still holds this step's gradients;
        - each of the grad_accum micro-steps uses the next batch from train_loader (moved
          to device); the gradients must end up equal to the gradient of the MEAN loss
          over all grad_accum micro-batches (Task 5);
        - when self.ddp is given, model.require_backward_grad_sync is True during the
          last micro-step only and False during the others (a no-op attribute on a plain
          model; DDP reads it in Module 14);
        - the optimizer update uses the learning rate schedule.get_lr(self.step, cfg) in
          EVERY parameter group (Task 4; until then cfg.max_lr);
        - from Task 6: the global gradient norm is measured, and the gradients are clipped
          to cfg.grad_clip when cfg.grad_clip > 0 (measured but not clipped otherwise).
          Where in the step this happens is part of Task 6 (notebook §9).
      Returns a dict of plain Python numbers (no tensors):
        "step"            the step index just taken (0 on the first call)
        "loss"            the mean training loss over the grad_accum micro-batches (float)
        "lr"              the learning rate used (float)
        "grad_norm"       the global gradient norm BEFORE clipping (float) (Task 6)
        "dt_ms"           wall-clock milliseconds for the whole step (Task 3)
        "tokens_per_sec"  tokens processed in the step (B * T * grad_accum * world_size)
                          divided by the step's time in seconds (Task 3)
      CUDA timing (Modules 13–15): synchronize the selected CUDA device before starting
      the timer and before reading its end. CUDA launches are asynchronous; a timer that
      measures only launch time cannot be used to estimate run cost. CPU needs no sync.
      Extra keys are allowed.

  evaluate(self) -> float                                                     [Task 7]
      Mean validation loss over cfg.eval_batches batches, always the SAME batches: reset
      val_loader first, then take eval_batches batches. No gradients are recorded, dropout
      is off (evaluation mode), and the model is returned to the mode it was in before the
      call. Returns a Python float. Does not touch train_loader.

  train(self, resume_from: str | Path | None = None) -> None             [Tasks 8, 9]
      Runs optimizer steps until self.step == cfg.max_steps. Rules for each step s:
        - evaluation: when cfg.eval_interval > 0 and (s % cfg.eval_interval == 0 or
          s == max_steps - 1), evaluate() runs BEFORE step s's update (as build-nanogpt
          does);
        - log, master only: one JSON line for step s in Path(cfg.log_dir) / "train.jsonl",
          holding the train_step dict, plus "val_loss" when step s was evaluated (the key
          is absent otherwise);
        - print, master only: a short line when cfg.log_interval > 0 and
          (s % log_interval == 0 or s == max_steps - 1);
        - checkpoint, master only, Task 9: when cfg.ckpt_interval > 0 and the number of
          steps done after step s (self.step) is a multiple of ckpt_interval or equals
          max_steps, a checkpoint Path(cfg.out_dir) / f"ckpt_{self.step:06d}.pt" written
          by your save_checkpoint, holding step = self.step, loader_state =
          {"train": <the train loader's state_dict()>}, the captured RNG state, and
          extra {"val_loss": <the latest val loss or None>}; plus a copy of that file
          (a copy, not a link) at Path(cfg.out_dir) / "latest.pt".
          [separate step after save_checkpoint: shutil.copy(path, Path(cfg.out_dir) / "latest.pt")]
      The log file and folders are created if missing. A fresh run (resume_from None)
      starts the log file empty; a resumed run appends to it.
      resume_from (Task 9): a checkpoint path. Before the loop, restore from it, with your
      checkpoint.py functions: model and optimizer (loaded onto device), self.step, the
      train loader's position (its "loader_state"["train"]), and the random number
      generators. Resuming from the checkpoint written after step k
      must reproduce the uninterrupted run's steps k, k+1, ... exactly (notebook §12).

-----------------------------------------------------------------------------------------
Module 12 additions (notebook §6 Task 3 and §7 Task 4). No signature changes. Everything
Module 11 specified stays true when cfg.dtype == "float32" and cfg.compile is False: in
that case your Module 11 tests must still pass unchanged.

  __init__                                                                  [Tasks 3, 4]
      - First of all: raise ValueError if cfg.dtype is not "float32" or "bfloat16"
        (before moving or building anything).
      - New attribute raw_model: the plain model you were given, after .to(device). Build
        the optimizer from it (raw_model.configure_optimizers(...)).
      - Call precision.configure_matmul_precision(self.device) (TF32 on CUDA, nothing on CPU),
        through the module as written here (a test replaces the function to see the call);
        do not call torch.set_float32_matmul_precision yourself.
      - model: if cfg.compile is True, torch.compile(raw_model) (call it as torch.compile,
        once, with raw_model); otherwise raw_model itself (the same object, so
        trainer.model is trainer.raw_model).
      - Rule: forward passes (train_step, evaluate) go through self.model; anything that
        needs parameter NAMES or the plain module (configure_optimizers, save_checkpoint,
        load_checkpoint on resume, and later generate and HellaSwag) uses self.raw_model.
        A compiled model's state_dict keys start with "_orig_mod." (notebook §7); the
        checkpoint must hold the raw names, exactly as in Module 11.

  train_step                                                                    [Task 3]
      - Each micro-step's forward pass AND loss (the call model(x, y)) runs inside
        precision.autocast_ctx(self.device, cfg.dtype). The division by grad_accum, the
        backward pass, clipping and the optimizer step run OUTSIDE it.
      - The loss is not cast to a lower precision; parameters and gradients stay float32
        (autocast changes the dtype of activations, never of the weights).

  evaluate                                                                      [Task 3]
      - The forward pass runs inside the same precision.autocast_ctx(self.device,
        cfg.dtype), so train and val losses are measured in the same precision.

-----------------------------------------------------------------------------------------
Module 14 additions (notebook §8 Task 5 to §11 Task 8). No signature changes. When ddp is
None, or world_size == 1, or no process group has been started (Module 11's tests pass a
stand-in DDPInfo with world_size 2 and no group), everything behaves exactly as above:
your Module 11 and 12 tests must still pass unchanged. The process group itself belongs to
the caller (setup_ddp / cleanup_ddp in mygpt/train/ddp.py); the Trainer never starts or
destroys it.

  __init__                                                                      [Task 5]
      - New attribute distributed: True iff world_size > 1 and a process group exists
        (dist.is_available() and dist.is_initialized()); False otherwise.
      - When distributed, after the optimizer is built from raw_model and after Module 12's
        optional torch.compile, wrap the model you would otherwise use for forward passes:
            self.model = DDP(<that model>, device_ids=[ddp.local_rank])   on a CUDA device
            self.model = DDP(<that model>)                                on the CPU
        using the name DDP imported at the top of this file (the tests replace it with a
        stand-in). raw_model stays the plain model; trainer.model.module is the wrapped one.
      - Module 12's rule now matters twice: forward passes through self.model; everything
        that needs parameter names or your GPT's own methods (configure_optimizers,
        save_checkpoint, load_checkpoint, later generate) through self.raw_model. A DDP
        wrapper has no configure_optimizers, and its state_dict keys start with "module."
        (notebook §8).

  train_step                                                                    [Task 6]
      - The require_backward_grad_sync flag (Module 11) is set on self.model, which is now
        the wrapper: DDP then all-reduces the gradients only during the last micro-step's
        backward. Gradients come out averaged over all processes; the Trainer itself
        never all-reduces gradients.
      - "loss" in the returned dict: when distributed, the mean over all processes of each
        process's accumulated loss (ddp_utils.all_reduce_mean on a tensor), so every
        process returns the same number: the loss over all B*T*grad_accum*world_size
        tokens of the step. grad_norm is measured as before (the averaged gradients are
        identical on every process, so is the norm).

  evaluate                                                                      [Task 7]
      - Each process evaluates cfg.eval_batches batches of ITS val shard (val_loader is
        sharded by make_loaders). When distributed, the returned float is the mean of
        the processes' means (ddp_utils.all_reduce_mean), identical on every process: the
        mean over world_size * eval_batches batches. Every process must call evaluate()
        at the same steps (it contains a collective).

  train                                                                         [Task 8]
      - Every process runs the whole loop (evaluate and train_step contain collectives);
        only the master appends to the log, prints and writes checkpoint files (Module 11).
      - Checkpoint steps, when distributed: EVERY process first takes part in
        dist.all_gather_object, which collects each process's
        train_loader.state_dict() into one list ordered by rank, the same list on every
        process (a collective: if only the master called it, it would wait forever;
        notebook §11 shows the call). Then the master saves with
        loader_state = {"train": <rank 0's state>, "train_by_rank": <the whole list>}.
        Not distributed: loader_state = {"train": train_loader.state_dict()} as before.
      - Every checkpoint records the number of processes: pass extra "meta" =
        {"time": <ISO-8601 string>, "git_sha": None, "torch_version": torch.__version__,
         "world_size": self.world_size} next to "val_loss" (extra replaces the default meta).
      - Resume requires the same B, T and shard content/order as the saved run; changing
        those while restoring positions is outside this assignment. Keep the frozen run
        config and manifest, even when the machine changes.
      - resume_from, when distributed: every process loads the same file
        (map_location=device) and restores its OWN loader position,
        ckpt["loader_state"]["train_by_rank"][ddp.rank]. If "train_by_rank" is missing or
        its length differs from world_size, raise ValueError naming both process counts
        (the data split would not line up). Not distributed: "train", as before.

  Checkpoint/resume correction (Module 14, 2026-10-13)                    [Task 8]
      - At each distributed checkpoint, collect BOTH the loader state AND
        checkpoint.capture_rng_state() from EVERY rank. A single all_gather_object of
        bundles is sufficient. Keep loader_state's train/train_by_rank structure above;
        also save top-level rng_by_rank = [rank 0 RNG dict, rank 1 RNG dict, ...], in rank
        order. The ordinary rng key holds rank 0's dict for format compatibility.
      - On distributed resume, restore rng_by_rank[ddp.rank], never rank 0's RNG on every
        rank. This includes torch CPU, every visible CUDA device's RNG state (the list
        indexes are device indexes within that rank), NumPy and Python. Use Module 11's
        capture/restore helpers; serialized RNG tensors may need returning to CPU.
      - Reject resume if saved meta.world_size differs from this run's world_size,
        including distributed -> single-process. Also reject missing/wrong-length
        train_by_rank or rng_by_rank in a distributed checkpoint. Changing process count
        is unsupported: identical local batch, accumulation, data, and process topology
        are prerequisites for reproducing the run. CPU float32 same-topology numerical
        equivalence is tested; cross-hardware trajectories are not promised.
      - All real distributed paths use loaders made by make_loaders (synchronized shard
        mode); direct Module 10 default loaders exist for upstream comparisons only.

Allowed: torch (incl. torch.nn.utils.clip_grad_norm_, torch.compile), time, json, shutil,
pathlib, datetime, your Module 09 model methods, your Module 10 loader methods,
schedule.get_lr, your checkpoint.py functions, (Module 12) your precision.py functions, and
(Module 14) torch.distributed, DistributedDataParallel, your ddp.py functions. Not allowed:
a ready-made trainer (Lightning, HF Trainer, ...).
-----------------------------------------------------------------------------------------
"""

from __future__ import annotations

import json
import shutil
import time
from datetime import datetime, timezone
from pathlib import Path

import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP

from mygpt.train import checkpoint, precision, schedule
from mygpt.train import ddp as ddp_utils

# Write your code below this line.

class Trainer:

  def __init__(self, cfg: TrainConfig, model: GPT, train_loader: DataLoaderLite,
               val_loader: DataLoaderLite, ddp: DDPInfo | None = None):
    if cfg.dtype != "float32" and cfg.dtype != "bfloat16":
      raise ValueError
    self.cfg = cfg
    self.train_loader = train_loader
    self.val_loader = val_loader
    self.ddp = ddp
    self.world_size = ddp.world_size if ddp is not None else 1
    self.is_master = ddp.is_master if ddp is not None else True
    self.device = ddp.device if ddp is not None else cfg.device
    self.grad_accum = cfg.total_batch_size // (cfg.B * cfg.T * self.world_size)
    if (cfg.total_batch_size % (cfg.B * cfg.T)) != 0:
      raise ValueError
    self.step = 0
    self.raw_model = model.to(self.device)
    self.model = torch.compile(self.raw_model) if cfg.compile else self.raw_model
    self.optimizer = self.raw_model.configure_optimizers(cfg.weight_decay, cfg.max_lr, cfg.betas, self.device)
    self.distributed = self.world_size > 1 and dist.is_available() and dist.is_initialized()
    self.synchronized_shards = False 
    if self.distributed:
      if str(self.device).startswith("cuda"):
        self.model = DDP(self.model, device_ids=[ddp.local_rank])
      else:
        self.model = DDP(self.model)
    
    precision.configure_matmul_precision(cfg.device)
 
  def train_step(self):
    t0 = time.perf_counter()
    loss_running = 0
    if not self.model.training:
      self.model.train()
    self.optimizer.zero_grad()
    self.model.require_backward_grad_sync = False
    for i in range(self.grad_accum):
      xs, ys = self.train_loader.next_batch()
      xs = xs.to(self.device)
      ys = ys.to(self.device)
      if self.ddp is not None and i+1 == self.grad_accum:
        self.model.require_backward_grad_sync = True
      with precision.autocast_ctx(self.device, self.cfg.dtype):
        logits, loss = self.model( xs, ys)
      loss_running += loss.item()
      (loss / self.grad_accum).backward()
    lr = schedule.get_lr(self.step, self.cfg)
    for group in self.optimizer.param_groups:
      group["lr"] = lr
    max_norm = self.cfg.grad_clip if self.cfg.grad_clip > 0 else float("inf")
    norm = torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=max_norm)
    self.optimizer.step()
    loss_final = loss_running / self.grad_accum
    if self.distributed:
     loss_tensor = torch.tensor(loss_final, device=self.device)
     loss_final = ddp_utils.all_reduce_mean(loss_tensor, self.world_size).item()
    self.step += 1
    t1 = time.perf_counter()
    return {"step": self.step - 1, "loss": loss_final, "lr": lr,"grad_norm": norm.item(), "dt_ms":(t1 - t0)*1000, "tokens_per_sec": self.cfg.B*self.cfg.T*self.grad_accum*self.world_size/(t1 - t0)}

  def evaluate(self):
    loss_running = 0
    self.val_loader.reset()
    was_training = self.model.training
    self.model.eval()
    with torch.no_grad():
      for batch in range(self.cfg.eval_batches):
        xs, ys = self.val_loader.next_batch()
        xs = xs.to(self.device)
        ys = ys.to(self.device)
        with precision.autocast_ctx(self.device, self.cfg.dtype):
          _, loss = self.model(xs, ys)
        loss_running += loss.item() / self.cfg.eval_batches
    
    if self.distributed:
      loss_tensor = torch.tensor(loss_running, device=self.device)
      loss_running = ddp_utils.all_reduce_mean(loss_tensor, self.world_size).item()

    if was_training:
      self.model.train()

    return loss_running

  def train(self, resume_from: str | Path | None = None):
    log_path = Path(self.cfg.log_dir) / "train.jsonl"
    latest_val_loss = None
    if self.is_master:
      log_path.parent.mkdir(parents=True, exist_ok=True)
      if resume_from is None:
        open(log_path, "w").close()
    if resume_from is not None:
      ckpt = checkpoint.load_checkpoint(Path(resume_from), self.raw_model, self.optimizer, self.device)
      self.step = ckpt["step"]
      saved_world_size = ckpt["meta"].get("world_size", 1)
      if saved_world_size != self.world_size:
        raise ValueError(f"checkpoint was saved with {saved_world_size} process(es), this run has {self.world_size}")
      if self.distributed:
        states = ckpt["loader_state"].get("train_by_rank")
        rngs = ckpt.get("rng_by_rank")
        if states is None or len(states) != self.world_size:
          raise ValueError(f"checkpoint has no loader state for {self.world_size} processes")
        if rngs is None or len(rngs) != self.world_size:
          raise ValueError(f"checkpoint has no RNG state for {self.world_size} processes")
        self.train_loader.load_state_dict(states[self.ddp.rank])
        checkpoint.restore_rng_state(rngs[self.ddp.rank])
      else:
        self.train_loader.load_state_dict(ckpt["loader_state"]["train"])
        checkpoint.restore_rng_state(ckpt["rng"])
      latest_val_loss = ckpt["val_loss"]
      
    while self.step < self.cfg.max_steps:
      eval_loss = None
      cur_step = self.step
      if self.cfg.eval_interval > 0 and (cur_step % self.cfg.eval_interval == 0 or cur_step == self.cfg.max_steps-1):
        eval_loss = self.evaluate()
      train_data = self.train_step()
      if eval_loss is not None:
        latest_val_loss = eval_loss
        train_data["val_loss"] = eval_loss
      do_ckpt = self.cfg.ckpt_interval > 0 and (self.step % self.cfg.ckpt_interval == 0 or cur_step == self.cfg.max_steps-1)
      if do_ckpt:
        loader_state = {"train": self.train_loader.state_dict()}
        rng_state = checkpoint.capture_rng_state()
        extra = {"val_loss": latest_val_loss,
                 "meta": {"time": datetime.now(timezone.utc).isoformat(), "git_sha": None,
                          "torch_version": torch.__version__, "world_size": self.world_size}}
        if self.distributed:
          bundles = [None] * self.world_size
          dist.all_gather_object(bundles, {"train": loader_state["train"], "rng": rng_state})
          all_positions = [b["train"] for b in bundles]
          all_rngs = [b["rng"] for b in bundles]
          loader_state = {"train": all_positions[0], "train_by_rank": all_positions}
          rng_state = all_rngs[0]
          extra["rng_by_rank"] = all_rngs
      if self.is_master:
        with open(log_path, "a") as f:
          f.write(json.dumps(train_data) + "\n")
        if self.cfg.log_interval > 0 and (cur_step % self.cfg.log_interval == 0 or cur_step == self.cfg.max_steps-1):
          print(f"step: {cur_step} | loss: {train_data["loss"]:.4f} | lr: {train_data["lr"]}")
        if do_ckpt:
          ckpt_path = Path(self.cfg.out_dir) / f"ckpt_{self.step:06d}.pt"
          checkpoint.save_checkpoint(ckpt_path, self.raw_model, self.optimizer, self.step, loader_state,
                                     self.cfg, rng_state, extra)
          shutil.copy(ckpt_path, Path(self.cfg.out_dir) / "latest.pt")
