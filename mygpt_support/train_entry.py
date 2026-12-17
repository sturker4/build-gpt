"""train_entry: run YOUR Trainer from a TOML config, from the command line. PROVIDED.

    uv run python -m mygpt_support.train_entry --config configs/tiny_cpu.toml --device cuda
    uv run python -m mygpt_support.train_entry --config configs/gpt2_124m_pilot.toml --B 32 --max-steps 20

It is Module 11 §13's notebook cell as a script (so it can run in a terminal on any
machine: laptop, workstation or rented GPU), plus three overrides for the pilot (--B,
--max-steps, --compile) and a summary line at the end: median tokens/sec and peak GPU
memory. Overrides change out_dir/log_dir too (e.g. logs/pilot_B32), so runs never
overwrite each other.
"""

from __future__ import annotations

import argparse
import dataclasses
import statistics

import torch

from mygpt_support.plotting import read_jsonl
from mygpt_support.testing import learner_attr


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Train with your Module 11 Trainer.")
    ap.add_argument("--config", required=True)
    ap.add_argument("--B", type=int, default=None, help="micro-batch override (Task 5)")
    ap.add_argument("--max-steps", type=int, default=None)
    ap.add_argument("--compile", action="store_true", help="set compile = true (Module 12 Task 4)")
    ap.add_argument("--device", default=None, help="override the config's device, e.g. cuda")
    ap.add_argument("--resume", default=None, help="checkpoint path to resume from (Module 11 Task 9)")
    args = ap.parse_args(argv)

    GPT = learner_attr("mygpt.model.gpt", "GPT", "M09")
    DataLoaderLite = learner_attr("mygpt.data.loader", "DataLoaderLite", "M10")
    load_config = learner_attr("mygpt.train.config", "load_config", "M11")
    Trainer = learner_attr("mygpt.train.loop", "Trainer", "M11")

    cfg = load_config(args.config)
    suffix = ""
    changes = {}
    if args.B is not None:
        changes["B"], suffix = args.B, suffix + f"_B{args.B}"
    if args.max_steps is not None:
        changes["max_steps"] = args.max_steps
    if args.compile:
        changes["compile"], suffix = True, suffix + "_compile"
    if args.device:
        changes["device"] = args.device
    if suffix:                                       # separate folders per variant
        changes["out_dir"], changes["log_dir"] = cfg.out_dir + suffix, cfg.log_dir + suffix
    cfg = dataclasses.replace(cfg, **changes)
    print("config:", cfg)

    torch.manual_seed(cfg.seed)
    model = GPT(cfg.model)
    trainer = Trainer(cfg, model,
                      DataLoaderLite(cfg.data_dir, "train", cfg.B, cfg.T),
                      DataLoaderLite(cfg.data_dir, "val", cfg.B, cfg.T))
    trainer.train(resume_from=args.resume)

    recs = read_jsonl(f"{cfg.log_dir}/train.jsonl")
    tps = [r["tokens_per_sec"] for r in recs if r["step"] >= 3]   # skip the slow first steps (allocation, compile)
    peak = torch.cuda.max_memory_allocated() / 2**30 if torch.cuda.is_available() else float("nan")
    if tps:
        print(f"SUMMARY B={cfg.B} compile={cfg.compile}: median {statistics.median(tps):,.0f} tok/s "
              f"over {len(tps)} steps, peak GPU memory {peak:.1f} GiB")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
