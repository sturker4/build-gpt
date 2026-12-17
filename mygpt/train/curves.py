"""Reading a run: smoothing a noisy curve and flagging spikes (PROVIDED — do not edit).

These two functions are provided, not assigned (learner decision, 2026-12-14). Module 12b §7
uses them on your Module 11 log; Module 15 uses them to watch the real run. Both take any
sequence of numbers (a list, or a column of a JSONL log such as
``[r["loss"] for r in read_jsonl(path)]``) and return plain Python values.

moving_average(values, window) -> list[float]
    Element i is the mean of the TRAILING window ending at i: values[i - window + 1] ...
    values[i] (i included), fewer points near the start. Same length as the input; never
    looks into the future. ValueError if window < 1.
        moving_average([1, 2, 3, 4, 5], 3)  -> [1.0, 1.5, 2.0, 3.0, 4.0]

find_spikes(values, window, factor) -> list[int]
    Indices i >= window where values[i] is not finite (nan, inf) or is strictly greater
    than factor * (mean of the window values just BEFORE i, i itself excluded).
    ValueError if window < 1.
        find_spikes([1, 1, 1, 1, 5, 1, 1], 3, 2.0)  -> [4]
    On a loss column it finds spikes and divergence; on a dt_ms column, slow steps.
"""

from __future__ import annotations

import math


def moving_average(values, window: int) -> list[float]:  # PROVIDED — do not edit
    """Trailing mean over ``window`` points (fewer at the start); same length as ``values``."""
    if window < 1:
        raise ValueError(f"window must be >= 1, got {window}")
    vals = [float(v) for v in values]
    out = []
    for i in range(len(vals)):
        chunk = vals[max(0, i - window + 1): i + 1]
        out.append(sum(chunk) / len(chunk))
    return out


def find_spikes(values, window: int, factor: float) -> list[int]:  # PROVIDED — do not edit
    """Indices i >= window that are non-finite or > factor * mean(values[i - window : i])."""
    if window < 1:
        raise ValueError(f"window must be >= 1, got {window}")
    vals = [float(v) for v in values]
    out = []
    for i in range(window, len(vals)):
        v = vals[i]
        base = sum(vals[i - window: i]) / window
        if not math.isfinite(v) or v > factor * base:
            out.append(i)
    return out
