"""Two-moons toy dataset for Module 01 (PROVIDED — do not edit).

Plain Python (``math`` and ``random``) only, so your scalar engine can consume it
directly: every point is a ``list`` of two Python floats and every label is the Python
int ``-1`` or ``+1``.

The construction follows scikit-learn's ``make_moons`` (same geometry, labels mapped from
{0, 1} to {-1, +1}), but uses Python's own random number generator, so the exact points
differ from scikit-learn's. It is deterministic: the same ``(n, noise, seed)`` always
returns the same lists, and it never touches Python's global ``random`` state (it uses a
private ``random.Random(seed)``), so calling it does not change how your network's
weights are initialized.
"""

from __future__ import annotations

import math
import random


def make_moons(n: int = 100, noise: float = 0.1, seed: int = 0) -> tuple[list[list[float]], list[int]]:  # PROVIDED — do not edit
    """Return ``n`` points on two interleaving half-circles, with labels -1 / +1.

    Args:
        n: total number of points. ``n // 2`` go on the upper moon (label -1), the rest
            on the lower moon (label +1).
        noise: standard deviation of Gaussian noise added independently to each
            coordinate. ``0.0`` gives points exactly on the curves.
        seed: seed of the private random generator (noise and shuffling).

    Returns:
        ``(X, y)`` where ``X`` is a list of ``n`` points ``[x0, x1]`` (Python floats) and
        ``y`` is a list of ``n`` Python ints, each ``-1`` or ``+1``. The order is shuffled.

    Geometry (before noise): the upper moon is ``(cos t, sin t)`` and the lower moon is
    ``(1 - cos t, 0.5 - sin t)`` for ``t`` evenly spaced in ``[0, pi]``. ``x0`` spans
    about ``[-1, 2]`` and ``x1`` about ``[-0.5, 1]``.

    Example:
        >>> X, y = make_moons(4, noise=0.0, seed=0)
        >>> len(X), len(y), sorted(set(y))
        (4, 4, [-1, 1])
    """
    if n < 2:
        raise ValueError("make_moons needs n >= 2")
    rng = random.Random(seed)
    n_out = n // 2
    n_in = n - n_out

    def linspace(count: int) -> list[float]:
        if count == 1:
            return [0.0]
        return [math.pi * i / (count - 1) for i in range(count)]

    points: list[tuple[list[float], int]] = []
    for t in linspace(n_out):
        points.append(([math.cos(t), math.sin(t)], -1))
    for t in linspace(n_in):
        points.append(([1.0 - math.cos(t), 0.5 - math.sin(t)], 1))

    if noise > 0:
        for p, _ in points:
            p[0] += rng.gauss(0.0, noise)
            p[1] += rng.gauss(0.0, noise)

    rng.shuffle(points)
    X = [[float(p[0]), float(p[1])] for p, _ in points]
    y = [int(label) for _, label in points]
    return X, y
