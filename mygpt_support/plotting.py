"""Tiny plotting and log-reading helpers (PROVIDED — nothing here is learner-owned).

matplotlib is an optional extra (``uv sync --extra plot``), so the course draws its curves
as text, which works everywhere, including in test output and over SSH on a GPU machine:

    from mygpt_support.plotting import text_plot, read_jsonl
    print(text_plot([0.1 * i for i in range(50)], title="a line"))
    records = read_jsonl("logs/tiny_cpu/train.jsonl")      # list of dicts, one per line

If matplotlib is installed, ``line_plot`` draws the same data as a real figure.
"""

from __future__ import annotations

import json
from pathlib import Path


def read_jsonl(path: str | Path) -> list[dict]:  # PROVIDED — do not edit
    """Return the JSON objects of a JSON-lines file (one object per non-empty line)."""
    out = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if line.strip():
            out.append(json.loads(line))
    return out


def text_plot(ys, xs=None, width: int = 64, height: int = 12, title: str = "") -> str:  # PROVIDED — do not edit
    """Draw ys (against xs, default 0..n-1) as a character plot and return it as a string.

    Each column shows the mean of the points that fall into it, as a '*'. The y range is
    printed on the left, the x range underneath.
    """
    ys = [float(y) for y in ys]
    if not ys:
        return "(no data)"
    xs = list(range(len(ys))) if xs is None else [float(x) for x in xs]
    x0, x1 = min(xs), max(xs)
    y0, y1 = min(ys), max(ys)
    if y1 == y0:
        y1 = y0 + 1e-12
    if x1 == x0:
        x1 = x0 + 1e-12
    cols: list[list[float]] = [[] for _ in range(width)]
    for x, y in zip(xs, ys):
        c = min(width - 1, int((x - x0) / (x1 - x0) * (width - 1) + 0.5))
        cols[c].append(y)
    grid = [[" "] * width for _ in range(height)]
    for c, vals in enumerate(cols):
        if vals:
            y = sum(vals) / len(vals)
            r = min(height - 1, int((y - y0) / (y1 - y0) * (height - 1) + 0.5))
            grid[height - 1 - r][c] = "*"
    lines = [title] if title else []
    for i, row in enumerate(grid):
        label = f"{y1:10.4g} |" if i == 0 else (f"{y0:10.4g} |" if i == height - 1 else " " * 10 + " |")
        lines.append(label + "".join(row))
    lines.append(" " * 11 + "+" + "-" * width)
    lines.append(" " * 12 + f"{x0:<12.6g}" + " " * max(0, width - 24) + f"{x1:>12.6g}")
    return "\n".join(lines)


def line_plot(ys, xs=None, title: str = "", ylabel: str = "", logy: bool = False):  # PROVIDED — do not edit
    """Draw a matplotlib line plot if matplotlib is installed; otherwise print text_plot."""
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        print(text_plot(ys, xs, title=title + "  (install the 'plot' extra for a real figure)"))
        return None
    fig, ax = plt.subplots(figsize=(7, 3.5))
    ax.plot(list(range(len(ys))) if xs is None else xs, ys)
    ax.set_title(title)
    ax.set_ylabel(ylabel)
    if logy:
        ax.set_yscale("log")
    ax.grid(alpha=0.3)
    return fig
