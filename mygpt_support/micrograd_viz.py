"""Graph printer for Module 01 (PROVIDED — do not edit; nothing here is learner-owned).

Karpathy copy-pastes one piece of code in his micrograd lecture: a graph drawer. This is
ours. It works with YOUR ``Value`` class from the first task on, because it reads only
four attributes: ``.data``, ``.grad``, ``._prev`` (the children) and ``._op`` (the label
of the operation that made the node).

    from mygpt_support.micrograd_viz import draw_graph
    a = Value(2.0); b = Value(-3.0); c = Value(10.0)
    e = a * b
    d = e + c
    draw_graph(d, locals())     # names nodes after your variables: a, b, c, e, d

It always PRINTS a table, one line per node, sorted by display name. This is a
visualization order, not a topological or backpropagation order:

    name    op      data      grad   children
    a               2.0000    0.0000
    b              -3.0000    0.0000
    e       *      -6.0000    0.0000  a, b
    ...

and, if Graphviz's ``dot`` program is installed, it also RETURNS a left-to-right
picture (an SVG the notebook displays). Without ``dot`` it returns ``None``.
"""

from __future__ import annotations

import os
import shutil
import subprocess
from collections import deque

_DOT_FALLBACKS = ("/opt/homebrew/bin/dot", "/usr/local/bin/dot", "/usr/bin/dot")


def _find_dot() -> str | None:  # PROVIDED — do not edit
    found = shutil.which("dot")
    if found:
        return found
    for path in _DOT_FALLBACKS:
        if os.path.exists(path):
            return path
    return None


def _collect_nodes(root) -> list:  # PROVIDED — do not edit
    """Collect nodes for drawing only; deliberately do not compute an evaluation order."""
    nodes = {}
    pending = deque([root])
    while pending:
        node = pending.popleft()
        if id(node) in nodes:
            continue
        nodes[id(node)] = node
        pending.extend(getattr(node, "_prev", ()) or ())
    return list(nodes.values())


def _num(x) -> str:  # PROVIDED — do not edit
    if isinstance(x, (int, float)):
        return f"{x:.4f}"
    return str(x)  # e.g. None while you are still filling in grads by hand


def _names_for(nodes: list, names: dict | None) -> dict[int, str]:  # PROVIDED — do not edit
    ids = {id(n) for n in nodes}
    labels: dict[int, str] = {}
    for key, val in (names or {}).items():
        if not isinstance(key, str) or key.startswith("_"):
            continue  # skip notebook internals such as _, _3, __
        if id(val) in ids and id(val) not in labels:
            labels[id(val)] = key  # first variable bound to this very object wins
    k = 0
    for n in nodes:
        if id(n) not in labels:
            labels[id(n)] = f"#{k}"  # an intermediate you did not give a name
            k += 1
    return labels


def _dot_escape(s: str) -> str:  # PROVIDED — do not edit
    for ch in '\\{}|<>"':
        s = s.replace(ch, "\\" + ch)
    return s


def draw_graph(root, names: dict | None = None):  # PROVIDED — do not edit
    """Print the computational graph below ``root``; return an SVG picture if ``dot`` exists.

    Args:
        root: the node to start from (usually the final output, e.g. ``L``).
        names: optional mapping from variable names to objects, e.g. ``locals()``. Each
            node is labelled with the first name bound to that very object (identity, not
            equal value). Nodes without a name are shown as ``#0``, ``#1``, ...

    Returns:
        ``IPython.display.SVG`` of the graph when the ``dot`` program and IPython are
        available, otherwise ``None`` (the table is printed in every case).
    """
    nodes = _collect_nodes(root)
    labels = _names_for(nodes, names)
    nodes.sort(key=lambda n: labels[id(n)])

    width = max([4] + [len(v) for v in labels.values()])
    print(f"{'name':<{width}}  {'op':<6} {'data':>10} {'grad':>10}   children")
    print("Display order only; derive your backpropagation order from the arrows.")
    for n in nodes:
        kids = ", ".join(labels[id(c)] for c in (getattr(n, "_prev", ()) or ()))
        op = str(getattr(n, "_op", "") or "")
        print(f"{labels[id(n)]:<{width}}  {op:<6} {_num(n.data):>10} {_num(getattr(n, 'grad', None)):>10}   {kids}")

    dot = _find_dot()
    if dot is None:
        print("(Graphviz `dot` not found: table only. On macOS: brew install graphviz)")
        return None

    lines = ["digraph G {", "  rankdir=LR;", '  node [fontname="Helvetica", fontsize=11];']
    for n in nodes:
        nid = f"n{id(n)}"
        label = (f"{{ {_dot_escape(labels[id(n)])} | data {_dot_escape(_num(n.data))} "
                 f"| grad {_dot_escape(_num(getattr(n, 'grad', None)))} }}")
        lines.append(f'  {nid} [shape=record, label="{label}"];')
        op = str(getattr(n, "_op", "") or "")
        if op:
            lines.append(f'  {nid}op [shape=ellipse, label="{_dot_escape(op)}"];')
            lines.append(f"  {nid}op -> {nid};")
    for n in nodes:
        op = str(getattr(n, "_op", "") or "")
        target = f"n{id(n)}op" if op else f"n{id(n)}"
        for c in (getattr(n, "_prev", ()) or ()):
            lines.append(f"  n{id(c)} -> {target};")
    lines.append("}")
    source = "\n".join(lines)

    try:
        svg = subprocess.run([dot, "-Tsvg"], input=source, capture_output=True, text=True,
                             timeout=20, check=True).stdout
    except (OSError, subprocess.SubprocessError) as err:
        print(f"(could not run Graphviz `dot`: {err}; table only)")
        return None
    try:
        from IPython.display import SVG
    except ImportError:
        return None
    return SVG(data=svg)
