"""Looking inside a model while it trains (PROVIDED — nothing here is learner-owned).

Module 12b uses these helpers on your Module 09 GPT. They are Karpathy's four plots from
makemore Part 3 ("Activations & Gradients"), rebuilt with hooks as in Module 04 §11b, and
printed as tables so they work without matplotlib (``uv sync --extra plot`` adds figures):

    viz #1  forward:   mean / std of what each layer outputs         -> forward_table
    viz #2  backward:  std of the gradient arriving at each layer    -> grad_table
    viz #3  per weight matrix: grad std / data std                   -> param_table
    viz #4  per step:  log10(update std / data std)                  -> record_updates, ratio_table

None of them changes the model: hooks only read, and ``record_updates`` compares each
weight before and after a step you supply (your Trainer's ``train_step``, or the stand-in
``standin_step`` below).
"""

from __future__ import annotations

import math
from contextlib import contextmanager

import torch

from mygpt_support.testing import learner_attr


# ── building blocks: a tiny GPT and its data ───────────────────────────────────────────


def tiny_gpt(n_layer: int = 4, n_embd: int = 128, n_head: int = 4, block_size: int = 64,
             vocab_size: int = 50304, seed: int = 0):  # PROVIDED — do not edit
    """YOUR Module 09 GPT with a small config (tiny_cpu's shape by default), seeded."""
    GPT = learner_attr("mygpt.model.gpt", "GPT", "M09")
    GPTConfig = learner_attr("mygpt.model.gpt", "GPTConfig", "M09")
    torch.manual_seed(seed)
    return GPT(GPTConfig(block_size=block_size, vocab_size=vocab_size, n_layer=n_layer,
                         n_head=n_head, n_embd=n_embd, dropout=0.0))


def shakespeare(B: int = 8, T: int = 64, split: str = "train", data_dir: str = "data/shakespeare"):  # PROVIDED — do not edit
    """YOUR Module 10 DataLoaderLite on the tiny Shakespeare shards (Module 10 §13)."""
    from pathlib import Path

    if not any(Path(data_dir).glob(f"*_{split}_*.bin")):
        raise FileNotFoundError(
            f"no {split} shards in {data_dir}. Create them once (Module 10 §13):\n"
            "  uv run python -m mygpt.data.prepare --source shakespeare --out_dir data/shakespeare --shard_size 200000"
        )
    DataLoaderLite = learner_attr("mygpt.data.loader", "DataLoaderLite", "M10")
    return DataLoaderLite(data_dir, split, B, T)


def gpt_points(model) -> dict:  # PROVIDED — do not edit
    """The places in a GPT worth watching, in forward order.

    "embed"   : transformer.drop, i.e. wte(idx) + wpe(pos), the residual stream entering block 0
    "block i" : the output of block i, i.e. the residual stream after block i
    "fc i"    : block i's mlp.c_fc output, the input to GELU (Module 03's hpreact)
    """
    t = model.transformer
    pts = {"embed": t["drop"]}
    for i, blk in enumerate(t["h"]):
        pts[f"block {i}"] = blk
    for i, blk in enumerate(t["h"]):
        pts[f"fc {i}"] = blk.mlp.c_fc
    return pts


# ── viz #1 and #2: activations and the gradients that arrive at them ──────────────────


@contextmanager
def watch(points: dict):  # PROVIDED — do not edit
    """Record each module's output during the forward passes inside the ``with`` block.

    Yields a dict name -> output tensor (the latest forward). Outputs that are part of the
    autograd graph also keep their gradient after ``loss.backward()`` (``retain_grad``,
    Module 04 §11b), so ``seen[name].grad`` is the gradient that arrived at that output.
    The hooks are removed when the block ends.
    """
    seen = {}

    def make(name):
        def hook(module, inputs, output):
            if output.requires_grad:
                output.retain_grad()
            seen[name] = output                     # returns None: the output is not replaced
        return hook

    handles = [m.register_forward_hook(make(n)) for n, m in points.items()]
    try:
        yield seen
    finally:
        for h in handles:
            h.remove()


def act_stats(t: torch.Tensor, flat_below: float | None = None) -> dict:  # PROVIDED — do not edit
    """mean and std of a tensor; with flat_below, also the % of entries below that value."""
    t = t.detach().float()
    out = {"mean": t.mean().item(), "std": t.std().item()}
    if flat_below is not None:
        out["pct_flat"] = (t < flat_below).float().mean().item() * 100
    return out


def forward_table(seen: dict, title: str = "", prefix: str = "") -> list[dict]:  # PROVIDED — do not edit
    """viz #1: print mean, std (and for the GELU inputs "fc i", % below -3) per watched output.

    Below -3, GELU's output is ~0 and nearly flat (its slope there is about -0.01), so those
    entries pass almost no gradient: the GELU version of a saturated tanh.
    Only names starting with ``prefix`` are shown. Returns the rows.
    """
    rows = []
    if title:
        print(title)
    for name, t in seen.items():
        if not name.startswith(prefix):
            continue
        s = act_stats(t, flat_below=-3.0 if name.startswith("fc") else None)
        rows.append({"name": name, **s})
        extra = f"   below -3: {s['pct_flat']:5.1f}%" if "pct_flat" in s else ""
        print(f"  {name:10s} mean {s['mean']:+.4f}   std {s['std']:.4f}{extra}")
    return rows


def grad_table(seen: dict, title: str = "", prefix: str = "") -> list[dict]:  # PROVIDED — do not edit
    """viz #2: print the std of the gradient that arrived at each watched output (after backward)."""
    rows = []
    if title:
        print(title)
    for name, t in seen.items():
        if not name.startswith(prefix) or t.grad is None:
            continue
        g = t.grad.float()
        rows.append({"name": name, "grad_std": g.std().item()})
        print(f"  {name:10s} grad std {rows[-1]['grad_std']:.3e}")
    return rows


# ── viz #3: per weight matrix, gradient size relative to the weights ──────────────────


def param_table(model, title: str = "") -> list[dict]:  # PROVIDED — do not edit
    """viz #3: for every 2-D parameter with a gradient: shape, data std, grad std, grad:data.

    A tied weight (wte = lm_head) is listed once, under its first name.
    """
    rows = []
    if title:
        print(title)
    for name, p in model.named_parameters():
        if p.ndim != 2 or p.grad is None:
            continue
        d, g = p.detach().float().std().item(), p.grad.float().std().item()
        rows.append({"name": name, "shape": tuple(p.shape), "data_std": d, "grad_std": g, "ratio": g / d})
        print(f"  {name:32s} {str(tuple(p.shape)):14s} data std {d:.2e}   grad std {g:.2e}   grad:data {g / d:.2e}")
    return rows


# ── viz #4: update:data over time, around any training step ───────────────────────────


def record_updates(model, step_fn, steps: int, every: int = 0) -> dict:  # PROVIDED — do not edit
    """Run ``step_fn()`` ``steps`` times and measure what each step did to each weight matrix.

    For every 2-D parameter p: log10( std(p_after - p_before) / std(p_before) ), per step.
    ``step_fn`` is any callable that performs ONE optimizer step on ``model`` and returns
    the loss (a float) or a dict with a "loss" key (your Trainer's ``train_step`` does).
    ``every`` > 0 prints the loss every that many steps.
    Returns {"loss": [...], "names": [...], "ratios": {name: [log10 ratio per step]}, "out": [...]}.
    """
    params = [(n, p) for n, p in model.named_parameters() if p.ndim == 2]
    res = {"loss": [], "names": [n for n, _ in params], "ratios": {n: [] for n, _ in params}, "out": []}
    for s in range(steps):
        before = [p.detach().clone() for _, p in params]
        out = step_fn()
        loss = out["loss"] if isinstance(out, dict) else out
        res["loss"].append(float(loss))
        res["out"].append(out)
        with torch.no_grad():
            for (n, p), b in zip(params, before):
                u = (p.detach() - b).float().std().item()
                d = b.float().std().item()
                res["ratios"][n].append(math.log10(u / d) if u > 0 and d > 0 else float("-inf"))
        if every and (s % every == 0 or s == steps - 1):
            print(f"  step {s:4d}  loss {float(loss):.4f}")
    return res


def short_name(name: str) -> str:  # PROVIDED — do not edit
    """'transformer.h.2.mlp.c_fc.weight' -> 'h2.mlp.c_fc'."""
    n = name.removeprefix("transformer.").removesuffix(".weight")
    return n.replace("h.", "h", 1) if n.startswith("h.") else n


def ratio_table(res: dict, at=(0, 1, 2, 5, 10, 20, 50, 99), title: str = "") -> None:  # PROVIDED — do not edit
    """viz #4 as a table: log10(update/data) per weight matrix at a few steps (-3 is the rule of thumb)."""
    n = len(res["loss"])
    cols = [s for s in at if s < n]
    if title:
        print(title)
    print(f"  {'step':14s}" + "".join(f"{s:>7d}" for s in cols))
    for name in res["names"]:
        r = res["ratios"][name]
        print(f"  {short_name(name):14s}" + "".join(f"{r[s]:7.2f}" for s in cols))
    print(f"  {'loss':14s}" + "".join(f"{res['loss'][s]:7.2f}" for s in cols))


def mean_ratio(res: dict, start: int = 0, end: int | None = None) -> dict:  # PROVIDED — do not edit
    """Mean log10(update/data) per weight matrix over steps [start, end)."""
    out = {}
    for name in res["names"]:
        r = [v for v in res["ratios"][name][start:end] if math.isfinite(v)]
        out[short_name(name)] = sum(r) / len(r) if r else float("-inf")
    return out


KINDS = ("wte", "wpe", "attn.c_attn", "attn.c_proj", "mlp.c_fc", "mlp.c_proj")


def kind_of(name: str) -> str:  # PROVIDED — do not edit
    """'transformer.h.2.mlp.c_fc.weight' -> 'mlp.c_fc' (the same matrix in every block)."""
    s = short_name(name)
    return s.split(".", 1)[1] if s.startswith("h") and "." in s else s


def summary_table(runs: dict, spans=((0, 10), (-20, None)), title: str = "") -> dict:  # PROVIDED — do not edit
    """Compare runs: mean log10(update/data) per kind of matrix (averaged over blocks), per span of steps.

    runs: label -> result of ``record_updates``. spans: (start, end) slices of the steps,
    default the first 10 and the last 20. The last column is the mean loss over the span.
    Returns {(label, span): {kind: value}}. "none" means the matrix never changed.
    """
    out = {}
    if title:
        print(title)
    print(f"  {'run':28s} {'steps':8s}" + "".join(f"{k:>12s}" for k in KINDS) + f"{'loss':>8s}")
    for label, res in runs.items():
        n = len(res["loss"])
        for a, b in spans:
            lo, hi = range(n)[slice(a, b)][0], range(n)[slice(a, b)][-1]
            row = {}
            for k in KINDS:
                vals = [v for name in res["names"] if kind_of(name) == k
                        for v in res["ratios"][name][a:b] if math.isfinite(v)]
                row[k] = sum(vals) / len(vals) if vals else None
            ls = [v for v in res["loss"][a:b] if math.isfinite(v)]
            loss = sum(ls) / len(ls) if ls else float("nan")
            out[(label, (a, b))] = row
            cells = "".join(f"{v:12.2f}" if v is not None else f"{'none':>12s}" for v in row.values())
            print(f"  {label[:28]:28s} {f'{lo}-{hi}':8s}" + cells + f"{loss:8.2f}")
    return out


# ── a stand-in for your Trainer's train_step ──────────────────────────────────────────


def standin_step(model, loader, optimizer: str = "adamw", lr: float = 1e-3, warmup_steps: int = 0,
                 weight_decay: float = 0.1, betas=(0.9, 0.95), grad_clip: float = 1.0):  # PROVIDED — do not edit
    """A minimal training step, so this module runs even while your Trainer is unfinished.

    Same anatomy as your Module 11 train_step with grad_accum = 1: next batch, forward,
    backward, clip, step. Learning rate: linear warmup over ``warmup_steps`` (Module 11's
    (step + 1) / warmup_steps), then constant ``lr`` (no cosine: these runs are short).
    optimizer "adamw" builds YOUR ``model.configure_optimizers`` (Module 09); "sgd" builds
    plain ``torch.optim.SGD`` (no momentum, no weight decay). Returns a no-argument function
    that does one step and returns {"step", "loss", "lr", "grad_norm"}.
    """
    if optimizer == "adamw":
        opt = model.configure_optimizers(weight_decay, lr, tuple(betas), "cpu")
    elif optimizer == "sgd":
        opt = torch.optim.SGD(model.parameters(), lr=lr)
    else:
        raise ValueError(f"optimizer must be 'adamw' or 'sgd', got {optimizer!r}")
    state = {"step": 0}

    def step():
        s = state["step"]
        cur = lr * (s + 1) / warmup_steps if s < warmup_steps else lr
        model.train()
        opt.zero_grad(set_to_none=True)
        x, y = loader.next_batch()
        _, loss = model(x, y)
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip if grad_clip > 0 else float("inf"))
        for g in opt.param_groups:
            g["lr"] = cur
        opt.step()
        state["step"] = s + 1
        return {"step": s, "loss": loss.item(), "lr": cur, "grad_norm": norm.item()}

    step.optimizer = opt
    return step


# ── drawing ────────────────────────────────────────────────────────────────────────────

MARKS = "*o+x#@%&=~"


def text_lines(series: dict, width: int = 64, height: int = 14, title: str = "", hline: float | None = None) -> str:  # PROVIDED — do not edit
    """Several curves (name -> list of y) in one character plot, one mark per curve.

    Like ``mygpt_support.plotting.text_plot`` but for several series; non-finite points are
    skipped; ``hline`` draws a row of '-' at that y (e.g. -3 for update:data).
    """
    ys_all = [v for ys in series.values() for v in ys if math.isfinite(v)]
    if hline is not None:
        ys_all.append(hline)
    if not ys_all:
        return "(no finite data)"
    n = max(len(ys) for ys in series.values())
    y0, y1 = min(ys_all), max(ys_all)
    if y1 == y0:
        y1 = y0 + 1e-12
    grid = [[" "] * width for _ in range(height)]

    def row(y):
        return height - 1 - min(height - 1, int((y - y0) / (y1 - y0) * (height - 1) + 0.5))

    if hline is not None:
        grid[row(hline)] = ["-"] * width
    for k, ys in enumerate(series.values()):
        mark = MARKS[k % len(MARKS)]
        cols: list[list[float]] = [[] for _ in range(width)]
        for i, y in enumerate(ys):
            if math.isfinite(y):
                cols[min(width - 1, int(i / max(1, n - 1) * (width - 1) + 0.5))].append(y)
        for c, vals in enumerate(cols):
            if vals:
                grid[row(sum(vals) / len(vals))][c] = mark
    lines = [title] if title else []
    for i, r in enumerate(grid):
        label = f"{y1:9.3g} |" if i == 0 else (f"{y0:9.3g} |" if i == height - 1 else " " * 9 + " |")
        lines.append(label + "".join(r))
    lines.append(" " * 10 + "+" + "-" * width)
    lines.append(" " * 11 + f"{0:<12d}" + " " * max(0, width - 24) + f"{n - 1:>12d}")
    lines.append("  " + "   ".join(f"{MARKS[k % len(MARKS)]} {name}" for k, name in enumerate(series)))
    return "\n".join(lines)


def plot_lines(series: dict, title: str = "", hline: float | None = None, ylabel: str = ""):  # PROVIDED — do not edit
    """A matplotlib figure of several curves if matplotlib is installed, else ``text_lines``."""
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        print(text_lines(series, title=title, hline=hline))
        return None
    fig, ax = plt.subplots(figsize=(9, 3.5))
    for name, ys in series.items():
        ax.plot(ys, label=name)
    if hline is not None:
        ax.axhline(hline, color="k", lw=1)
    ax.set_title(title)
    ax.set_ylabel(ylabel)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=7, ncol=2)
    return fig


# ── mystery runs (§8) ───────────────────────────────────────────────────────────────────


def load_mysteries(path="modules/12b_reading_a_model/tests/fixtures/m12b_mysteries.json") -> list[dict]:  # PROVIDED — do not edit
    """The recorded mystery runs: a list of dicts (see that folder's PROVENANCE.md)."""
    import json
    from pathlib import Path

    return json.loads(Path(path).read_text(encoding="utf-8"))


def show_mystery(run: dict) -> None:  # PROVIDED — do not edit
    """Print everything recorded about one mystery run: init numbers, curves, ratios."""
    print(f"=== {run['name']} ===   ({run['setup']})")
    print(f"loss at step 0: {run['loss'][0]:.3f}    ln(vocab) = {math.log(run['vocab_size']):.3f}")
    print("forward at init (residual stream std per block):",
          "  ".join(f"{k} {v:.3f}" for k, v in run["resid_std"].items()))
    print("val loss (10 val batches, inputs and targets from the val shard):",
          "  ".join(f"step {k}: {v:.2f}" for k, v in run["val_loss"].items()))
    loss = [v if math.isfinite(v) else float("nan") for v in run["loss"]]
    print(text_lines({"train loss": loss}, title="train loss per step", height=10))
    print(text_lines({"grad_norm (before clipping)": run["grad_norm"]}, title="grad norm per step", height=8))
    print("log10(update/data), mean over steps:")
    for label, (a, b) in (("first 10", (0, 10)), ("last 20", (-20, None))):
        r = {k: v[a:b] for k, v in run["ratios"].items()}
        cells = []
        for k, v in r.items():
            vals = [x for x in v if x is not None and math.isfinite(x)]
            cells.append(f"{k} {sum(vals) / len(vals):+.2f}" if vals else f"{k}   none")
        print(f"  {label:9s} " + "  ".join(cells))
