"""Module 14 two-process check (PROVIDED — do not edit). Run by test_m14_torchrun.py, not by pytest directly.

    torchrun --nproc_per_node 2 modules/14_ddp/tests/ddp_check.py <data_dir> <work_dir>

Every rank runs the same phases with YOUR code (setup_ddp, make_loaders, Trainer,
cleanup_ddp) on the CPU with gloo, compares itself with a one-process computation that it
does locally, and writes <work_dir>/result_rank<r>.json. On the first exception it writes
the traceback into that file and exits with code 1 (torchrun then stops the other rank).
The pytest side reads both files and asserts, with messages saying what was compared.

Phases:
  setup      setup_ddp(): DDPInfo fields, process group initialised, backend
  loaders    make_loaders(cfg, info): the first 6 train windows of this rank (rank 0 also
             records the first 12 windows of a one-process loader)
  wrap       Trainer(..., ddp=info): wrapper type, raw_model, optimizer parameters
  evaluate   trainer.evaluate() vs a one-process evaluate over twice as many batches
  step       one train_step(): every gradient of raw_model vs a one-process train_step on
             the same data (grad_accum doubled), the logged loss, the number of gradient
             all-reduces DDP performed (counted with a communication hook)
  io         train() for 4 steps with checkpoints every 2: which files each rank wrote
             (each rank gets its own folders, so a non-master write is visible), the
             checkpoint's keys, meta and loader states
  resume     every rank resumes from rank 0's ckpt_000002.pt into fresh folders
  cleanup    cleanup_ddp(): no process group left; a second call is harmless
"""

from __future__ import annotations

import dataclasses
import json
import os
import random

import numpy as np
import sys
import traceback
from pathlib import Path

import torch
import torch.distributed as dist
from torch.distributed.algorithms.ddp_comm_hooks import default_hooks
from torch.nn.parallel import DistributedDataParallel as RealDDP

from mygpt_support.testing import learner_attr

MODEL = dict(block_size=16, vocab_size=64, n_layer=2, n_head=2, n_embd=32, dropout=0.0, bias=True)
B, T, EVAL_BATCHES = 2, 16, 3


def main(data_dir: str, work_dir: str) -> None:
    work = Path(work_dir)
    res: dict = {}
    rank_env = int(os.environ.get("RANK", "-1"))
    out = work / f"result_rank{rank_env}.json"
    phase = "import"

    def save():
        out.write_text(json.dumps(res, indent=1))

    try:
        GPT = learner_attr("mygpt.model.gpt", "GPT", "M09")
        GPTConfig = learner_attr("mygpt.model.gpt", "GPTConfig", "M09")
        DataLoaderLite = learner_attr("mygpt.data.loader", "DataLoaderLite", "M10")
        TrainConfig = learner_attr("mygpt.train.config", "TrainConfig", "M11")
        Trainer = learner_attr("mygpt.train.loop", "Trainer", "M11")
        setup_ddp = learner_attr("mygpt.train.ddp", "setup_ddp", "M14")
        cleanup_ddp = learner_attr("mygpt.train.ddp", "cleanup_ddp", "M14")
        make_loaders = learner_attr("mygpt.train.ddp", "make_loaders", "M14")

        phase = "setup"
        info = setup_ddp()
        r, W = info.rank, info.world_size
        res["setup"] = {
            "rank": info.rank, "local_rank": info.local_rank, "world_size": info.world_size,
            "device": info.device, "is_master": info.is_master,
            "initialized": dist.is_initialized(),
            "backend": str(dist.get_backend()) if dist.is_initialized() else None,
            "dist_rank": dist.get_rank() if dist.is_initialized() else None,
        }

        def cfg_for(name, **kw):
            args = dict(B=B, T=T, total_batch_size=B * T * 2 * W, max_steps=4, warmup_steps=0, max_lr=1e-3,
                        min_lr=1e-3, weight_decay=0.1, betas=(0.9, 0.95), grad_clip=1.0, eval_interval=0,
                        eval_batches=EVAL_BATCHES, log_interval=0, ckpt_interval=0, seed=0, dtype="float32",
                        compile=False, device="cpu")
            args.update(kw)
            return TrainConfig(model=GPTConfig(**MODEL), data_dir=data_dir, out_dir=str(work / name / "ckpt"),
                               log_dir=str(work / name / "logs"), **args)

        def one_process(cfg):
            """The same model and data in ONE process: no ddp, loaders not sharded."""
            torch.manual_seed(0)
            m = GPT(cfg.model)
            tl = DataLoaderLite(cfg.data_dir, "train", cfg.B, cfg.T)
            vl = DataLoaderLite(cfg.data_dir, "val", cfg.B, cfg.T)
            return Trainer(cfg, m, tl, vl, None)

        phase = "loaders"
        cfg = cfg_for(f"rank{r}_scratch")
        tl, vl = make_loaders(cfg, info)
        res["loaders"] = {"train_x": [tl.next_batch()[0].tolist() for _ in range(6)],
                          "val_x": [vl.next_batch()[0].tolist() for _ in range(2)]}
        if r == 0:
            single = DataLoaderLite(data_dir, "train", B, T)
            res["loaders"]["single_x"] = [single.next_batch()[0].tolist() for _ in range(12)]

        phase = "wrap"
        torch.manual_seed(0)
        model = GPT(cfg.model)
        tl, vl = make_loaders(cfg, info)
        tr = Trainer(cfg, model, tl, vl, info)
        opt_ids = {id(p) for g in tr.optimizer.param_groups for p in g["params"]}
        res["wrap"] = {
            "model_type": type(tr.model).__name__,
            "is_real_ddp": isinstance(tr.model, RealDDP),
            "wrapper_holds_raw": isinstance(tr.model, RealDDP) and tr.model.module is model,
            "raw_is_given_model": getattr(tr, "raw_model", None) is model,
            "optimizer_on_raw_params": opt_ids == {id(p) for p in model.parameters()},
            "grad_accum": tr.grad_accum,
        }
        calls = {"n": 0}

        def counting_hook(state, bucket):
            calls["n"] += 1
            return default_hooks.allreduce_hook(state, bucket)

        if isinstance(tr.model, RealDDP):
            tr.model.register_comm_hook(None, counting_hook)

        phase = "evaluate"
        ref = one_process(dataclasses.replace(cfg, total_batch_size=B * T * 2 * W, eval_batches=EVAL_BATCHES * W))
        val = tr.evaluate()
        ref_val = ref.evaluate()
        res["evaluate"] = {"val": val, "ref_val": ref_val, "type": type(val).__name__}

        phase = "step"
        rec = tr.train_step()
        # Independent numerical oracle: one full batch, direct autograd, no Trainer train_step.
        # Four unsharded windows equal the two ranks' two micro-batches each.
        windows = [ref.train_loader.next_batch() for _ in range(ref.grad_accum)]
        full_x = torch.cat([xy[0] for xy in windows], dim=0)
        full_y = torch.cat([xy[1] for xy in windows], dim=0)
        ref.raw_model.train()
        ref.raw_model.zero_grad(set_to_none=True)
        logits, _ = ref.raw_model(full_x)
        full_loss = torch.nn.functional.cross_entropy(logits.reshape(-1, logits.size(-1)), full_y.reshape(-1))
        full_loss.backward()
        full_norm = torch.nn.utils.clip_grad_norm_(ref.raw_model.parameters(), cfg.grad_clip)
        ref_rec = {"loss": float(full_loss.detach()), "grad_norm": float(full_norm)}
        grads = dict(model.named_parameters())
        diffs = {}
        for n, p in getattr(ref, "raw_model", ref.model).named_parameters():
            g, rg = grads[n].grad, p.grad
            diffs[n] = None if g is None or rg is None else float((g - rg).abs().max())
        res["step"] = {
            "loss": float(rec["loss"]), "ref_loss": float(ref_rec["loss"]),
            "grad_norm": float(rec["grad_norm"]), "ref_grad_norm": float(ref_rec["grad_norm"]),
            "grad_maxdiff": diffs, "allreduce_calls": calls["n"], "ref_grad_accum": ref.grad_accum,
            "grad_sum": float(sum(p.grad.double().sum() for p in model.parameters() if p.grad is not None)),
        }

        phase = "io"
        cfg_io = cfg_for(f"rank{r}", max_steps=4, ckpt_interval=2, eval_interval=2)
        cfg_io = dataclasses.replace(cfg_io, model=GPTConfig(**{**MODEL, "dropout": 0.2}))
        torch.manual_seed(0)
        model = GPT(cfg_io.model)
        torch.manual_seed(200 + r)
        np.random.seed(300 + r)
        random.seed(400 + r)
        tl, vl = make_loaders(cfg_io, info)
        Trainer(cfg_io, model, tl, vl, info).train()
        own_state = tl.state_dict()
        from mygpt.train.checkpoint import capture_rng_state
        final_rng = capture_rng_state()
        final_params = {name: tensor.detach().clone() for name, tensor in model.state_dict().items()}
        dist.barrier()  # rank 1 must not read rank 0's checkpoint before it is written
        mine = work / f"rank{r}"
        io = {"wrote_anything": mine.exists(), "files": sorted(str(p.relative_to(mine)) for p in mine.rglob("*")
                                                                 if p.is_file()) if mine.exists() else [],
              "loader_state": own_state}
        if r == 0:
            ck = torch.load(mine / "ckpt" / "latest.pt", map_location="cpu", weights_only=False)
            io["ckpt_keys_with_module_prefix"] = [k for k in ck["model"] if k.startswith("module.")][:3]
            io["ckpt_n_keys"] = len(ck["model"])
            io["meta_world_size"] = ck.get("meta", {}).get("world_size")
            io["ckpt_step"] = ck.get("step")
            io["loader_state_ckpt"] = ck.get("loader_state")
            io["rng_rank_count"] = len(ck.get("rng_by_rank", []))
            io["rng_ranks_differ"] = not torch.equal(ck["rng_by_rank"][0]["torch"], ck["rng_by_rank"][1]["torch"])
            log = mine / "logs" / "train.jsonl"
            io["log"] = [json.loads(line) for line in log.read_text().splitlines() if line.strip()] if log.exists() else []
            plain = GPT(cfg_io.model)
            try:
                plain.load_state_dict(ck["model"])
                io["loads_into_plain_gpt"] = True
            except Exception as err:  # noqa: BLE001
                io["loads_into_plain_gpt"] = f"{type(err).__name__}: {str(err)[:200]}"
        res["io"] = io

        phase = "resume"
        cfg_res = cfg_for(f"resume{r}", max_steps=4, ckpt_interval=0, eval_interval=2)
        cfg_res = dataclasses.replace(cfg_res, model=cfg_io.model)
        torch.manual_seed(123)  # other weights: everything must come from the checkpoint
        model = GPT(cfg_res.model)
        tl, vl = make_loaders(cfg_res, info)
        Trainer(cfg_res, model, tl, vl, info).train(resume_from=str(work / "rank0" / "ckpt" / "ckpt_000002.pt"))
        restored_rng = capture_rng_state()
        rs = {"loader_state": tl.state_dict(),
              "torch_rng_matches": torch.equal(final_rng["torch"], restored_rng["torch"]),
              "numpy_rng_matches": np.array_equal(final_rng["numpy"][1], restored_rng["numpy"][1]),
              "python_rng_matches": final_rng["python"] == restored_rng["python"],
              "parameter_maxdiff": max(float((model.state_dict()[n] - p).abs().max()) for n, p in final_params.items())}
        if r == 0:
            log = work / f"resume{r}" / "logs" / "train.jsonl"
            rs["log"] = [json.loads(line) for line in log.read_text().splitlines() if line.strip()] if log.exists() else []
        res["resume"] = rs
        dist.barrier()

        phase = "cleanup"
        cleanup_ddp()
        after = dist.is_initialized()
        cleanup_ddp()  # a second call must be harmless
        res["cleanup"] = {"initialized_after": after, "second_call_ok": True}
        res["ok"] = True
        save()
    except BaseException as err:  # noqa: BLE001
        res["error"] = {"phase": phase, "type": type(err).__name__, "message": str(err)[:2000],
                        "traceback": traceback.format_exc()[-4000:]}
        save()
        sys.stdout.flush()
        os._exit(1)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
