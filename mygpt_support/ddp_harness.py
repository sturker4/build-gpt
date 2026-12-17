"""Module 14 plumbing (PROVIDED — do not edit): launch several processes with torchrun.

Three things live here (``run_demo`` is a notebook helper around the first):

1. ``run_torchrun(args, nproc=2, timeout=...)``: starts
   ``python -m torch.distributed.run --nproc_per_node <nproc> ... <args>`` from the
   repository root, waits at most ``timeout`` seconds, and returns the finished process
   (``returncode``, ``stdout``; stderr is merged into stdout). If the processes are still
   running at the deadline, the whole process group is killed and ``TimeoutError`` is
   raised with the last lines of output, so a deadlocked collective can never hang a test
   or a notebook cell. The Module 14 tests and notebook use it.

   It uses a fixed rendezvous on 127.0.0.1 and a free port (``--master_addr 127.0.0.1
   --master_port <free>``) instead of ``--standalone``: on some macOS setups
   ``--standalone`` waits forever on an IPv6 reverse lookup. On the Linux GPU machine
   ``torchrun --standalone --nproc_per_node N ...`` is the usual spelling and is
   equivalent.

2. A small launcher for real runs, built only from YOUR functions:

       torchrun --nproc_per_node 2 -m mygpt_support.ddp_harness --config configs/tiny_cpu.toml

   or, from Python, ``run_torchrun(["-m", "mygpt_support.ddp_harness", "--config", ...])``.
   Every process: ``setup_ddp()`` -> ``load_config`` -> seed ``cfg.seed`` -> build ``GPT``
   (identical initial weights on every rank) -> seed ``cfg.seed + rank`` (dropout masks
   differ per rank; the data order does not depend on any seed, Module 14 §9) ->
   ``make_loaders(cfg, info)`` -> ``Trainer(cfg, model, train, val, ddp=info).train(resume)``
   -> ``cleanup_ddp()``. Without torchrun (``python -m mygpt_support.ddp_harness ...``) the
   same code runs as one process.
"""

from __future__ import annotations

import argparse
import dataclasses
import os
import signal
import socket
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def free_port() -> int:  # PROVIDED — do not edit
    """A TCP port on 127.0.0.1 that was free a moment ago."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def torchrun_cmd(args: list[str], nproc: int = 2, port: int | None = None) -> list[str]:  # PROVIDED — do not edit
    """The command line run_torchrun executes (useful to print and copy)."""
    return [
        sys.executable, "-m", "torch.distributed.run",
        "--nnodes", "1", "--nproc_per_node", str(nproc),
        "--master_addr", "127.0.0.1", "--master_port", str(port or free_port()),
        *[str(a) for a in args],
    ]


def run_torchrun(args: list[str], nproc: int = 2, timeout: float = 120.0, env: dict | None = None,
                 cwd: str | Path | None = None) -> subprocess.CompletedProcess:  # PROVIDED — do not edit
    """Run ``torchrun`` with ``nproc`` processes; kill everything after ``timeout`` seconds.

    ``args`` is what follows the torchrun options: a script path and its arguments, or
    ``["-m", "package.module", ...]``. Returns a CompletedProcess with text ``stdout``
    (stderr merged in). Raises TimeoutError (with the output so far) at the deadline.
    """
    import tempfile

    full_env = dict(os.environ)
    full_env.setdefault("OMP_NUM_THREADS", "1")
    full_env["PYTHONUNBUFFERED"] = "1"
    if env:
        full_env.update(env)
    cmd = torchrun_cmd(args, nproc=nproc)
    # Output goes to a file, not a pipe: torchrun starts each worker in its own session, and a
    # worker that outlives torchrun would keep a pipe open forever.
    with tempfile.TemporaryFile(mode="w+") as log:
        proc = subprocess.Popen(cmd, cwd=str(cwd or ROOT), env=full_env, stdout=log, stderr=subprocess.STDOUT,
                                text=True, start_new_session=True)
        try:
            proc.wait(timeout=timeout)
            timed_out = False
        except subprocess.TimeoutExpired:
            timed_out = True
            _kill_tree(proc.pid)
            proc.wait()
        log.seek(0)
        out = log.read()
    if timed_out:
        tail = "\n".join(out.splitlines()[-30:])
        raise TimeoutError(
            f"torchrun did not finish within {timeout:.0f} s and was killed. A common cause is a collective "
            f"(all_reduce, all_gather_object, DDP's backward) that one rank calls and another never reaches.\n"
            f"Last output:\n{tail}"
        )
    return subprocess.CompletedProcess(cmd, proc.returncode, out, None)


def _kill_tree(pid: int) -> None:  # PROVIDED — do not edit
    """SIGKILL a process and all its descendants (torchrun's workers are in their own sessions)."""
    try:
        table = subprocess.run(["ps", "-A", "-o", "pid=,ppid="], capture_output=True, text=True).stdout
        children: dict[int, list[int]] = {}
        for line in table.splitlines():
            parts = line.split()
            if len(parts) == 2:
                children.setdefault(int(parts[1]), []).append(int(parts[0]))
        todo, found = [pid], []
        while todo:
            p = todo.pop()
            found.append(p)
            todo.extend(children.get(p, []))
    except Exception:  # noqa: BLE001
        found = [pid]
    for p in reversed(found):
        try:
            os.kill(p, signal.SIGKILL)
        except (ProcessLookupError, PermissionError):
            pass


_NOISE = ("Redirects are currently not supported", "OMP_NUM_THREADS", "*****", "[W", "UserWarning", "warnings.warn")


def run_demo(code: str, nproc: int = 2, timeout: float = 60.0) -> str:  # PROVIDED — do not edit
    """Write `code` to a temporary script, run it under torchrun, print its output, return it.

    Lines are printed sorted by their leading "[rank N]" tag when the script prints one
    (the processes' output otherwise interleaves arbitrarily), with torchrun's own
    warnings removed. Never raises: if torchrun cannot run here or times out, it prints why.
    """
    import tempfile
    import textwrap

    path = Path(tempfile.mkdtemp(prefix="m14_demo_")) / "demo.py"
    path.write_text(textwrap.dedent(code))
    try:
        res = run_torchrun([str(path)], nproc=nproc, timeout=timeout)
    except TimeoutError as err:
        print(err)
        return str(err)
    except Exception as err:  # noqa: BLE001
        msg = f"could not run torchrun here ({type(err).__name__}: {err}); the tests marked ddp will not run either."
        print(msg)
        return msg
    lines = [ln for ln in res.stdout.splitlines() if ln.strip() and not any(n in ln for n in _NOISE)
             and not (len(ln) > 5 and ln[0] in "WIE" and ln[1:5].isdigit())]
    tagged = [ln for ln in lines if ln.startswith("[rank ")]
    other = [ln for ln in lines if not ln.startswith("[rank ")]
    text = "\n".join(sorted(tagged, key=lambda ln: int(ln[6:ln.index("]")])) + other)
    if res.returncode != 0:
        text += f"\n(torchrun exit code {res.returncode})"
    print(text)
    return text


def train_main(argv: list[str] | None = None) -> None:  # PROVIDED — do not edit
    """Launcher: every process builds the same model and trains its shard (see the module docstring)."""
    import torch

    from mygpt_support.testing import learner_attr

    p = argparse.ArgumentParser(description="Train with your Trainer on 1 or more processes (Module 14).")
    p.add_argument("--config", required=True)
    p.add_argument("--max-steps", type=int, default=None)
    p.add_argument("--out-dir", default=None)
    p.add_argument("--log-dir", default=None)
    p.add_argument("--resume", default=None, help="checkpoint path to resume from")
    a = p.parse_args(argv)

    setup_ddp = learner_attr("mygpt.train.ddp", "setup_ddp", "M14")
    cleanup_ddp = learner_attr("mygpt.train.ddp", "cleanup_ddp", "M14")
    make_loaders = learner_attr("mygpt.train.ddp", "make_loaders", "M14")
    load_config = learner_attr("mygpt.train.config", "load_config", "M11")
    Trainer = learner_attr("mygpt.train.loop", "Trainer", "M11")
    GPT = learner_attr("mygpt.model.gpt", "GPT", "M09")

    info = setup_ddp()
    try:
        cfg = load_config(a.config)
        changes = {k: v for k, v in (("max_steps", a.max_steps), ("out_dir", a.out_dir), ("log_dir", a.log_dir))
                   if v is not None}
        cfg = dataclasses.replace(cfg, **changes)
        torch.manual_seed(cfg.seed)
        model = GPT(cfg.model)
        torch.manual_seed(cfg.seed + info.rank)
        train_loader, val_loader = make_loaders(cfg, info)
        if info.is_master:
            print(f"world_size {info.world_size} | device {info.device} | config {a.config}", flush=True)
        Trainer(cfg, model, train_loader, val_loader, ddp=info).train(resume_from=a.resume)
    finally:
        cleanup_ddp()


if __name__ == "__main__":
    train_main()
