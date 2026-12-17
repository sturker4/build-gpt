"""Module 12b checks of the PROVIDED mygpt/train/curves.py (moved from Module 12 on 2026-12-14).

moving_average and find_spikes are provided code now (notebook §8). These tests guard them:
hand-worked expected values (short lists of small integers) plus one synthetic JSONL log
written in tmp_path and read back with mygpt_support.plotting.read_jsonl, shaped like the
logs your Trainer writes (Module 11 Task 8): a loss that falls with noise and then
diverges, and one step that takes 10x longer. A failure here means curves.py was edited.
"""

from __future__ import annotations

import json
import math

import pytest

from mygpt_support.plotting import read_jsonl, text_plot

FILE = "mygpt/train/curves.py (provided; restore it if you edited it)"


def C(name):
    import mygpt.train.curves as curves

    return getattr(curves, name)


def synthetic_log(path):
    """60 steps: loss 10 -> ~4 with a +-0.3 zigzag, a spike to 9 at step 45, nan from step 50;
    dt_ms 100 everywhere except step 30 (1000 ms, a 10x slowdown)."""
    recs = []
    for s in range(60):
        loss = 4.0 + 6.0 * math.exp(-s / 8) + (0.3 if s % 2 else -0.3)
        if s == 45:
            loss = 9.0
        if s >= 50:
            loss = float("nan")
        dt = 1000.0 if s == 30 else 100.0
        recs.append({"step": s, "loss": loss, "lr": 1e-3, "grad_norm": 1.0, "dt_ms": dt,
                     "tokens_per_sec": 1024 / (dt / 1000)})
    with open(path, "w") as f:
        for r in recs:
            f.write(json.dumps(r) + "\n")  # json writes nan as NaN, which json.loads reads back
    return recs


# ── moving_average ────────────────────────────────────────────────────────────────────────────


class TestMovingAverage:
    def test_hand_examples(self):
        ma = C("moving_average")
        cases = [(([1, 2, 3, 4, 5], 2), [1.0, 1.5, 2.5, 3.5, 4.5]),
                 (([1, 2, 3, 4, 5], 3), [1.0, 1.5, 2.0, 3.0, 4.0]),
                 (([4, 8], 1), [4.0, 8.0]),
                 (([3, 6, 9], 10), [3.0, 4.5, 6.0])]
        for (vals, w), expected in cases:
            got = ma(vals, w)
            assert isinstance(got, list) and got == pytest.approx(expected, abs=1e-12), (
                f"moving_average({vals}, {w}): expected {expected}, observed {got!r}. Element i averages the window "
                f"points ENDING at i (i included), fewer at the start. ({[1.5, 2.5, 3.5, 4.5, 5.0]} for the first case "
                f"would be a window looking forward; a window of {w + 1} or {w - 1} points is the classic off-by-one.) "
                f"Check {FILE}."
            )

    def test_edges(self):
        ma = C("moving_average")
        assert ma([], 5) == [], "an empty input gives an empty list"
        out = ma((2, 4), 2)
        assert out == [2.0, 3.0] and all(type(v) is float for v in out), (
            f"any sequence (a tuple here) works and the result is a list of floats; observed {out!r}"
        )
        with pytest.raises(ValueError):
            ma([1, 2], 0)

    def test_smooths_a_zigzag(self):
        ma = C("moving_average")
        zig = [5 + (1 if i % 2 else -1) for i in range(20)]  # 4, 6, 4, 6, ...
        sm = ma(zig, 4)
        assert sm[3:] == pytest.approx([5.0] * 17), (
            f"a zigzag 4, 6, 4, 6, ... averaged over 4 points is 5 from index 3 on; observed {sm[3:6]}... "
            f"Check {FILE}."
        )


# ── find_spikes ────────────────────────────────────────────────────────────────────────────


class TestFindSpikes:
    def test_hand_examples(self):
        fs = C("find_spikes")
        cases = [(([1, 1, 1, 1, 5, 1, 1], 3, 2.0), [4]),
                 (([1, 1, 1, 2, 1], 3, 2.0), []),
                 (([1, 1, float("nan"), 1], 2, 3.0), [2]),
                 (([100, 1, 1, 1], 2, 2.0), []),
                 (([2, 2, 2, 7, 2], 1, 3.0), [3]),
                 (([1, 1, 1, float("inf"), 1], 3, 2.0), [3])]
        for (vals, w, f), expected in cases:
            got = fs(vals, w, f)
            assert list(got) == expected, (
                f"find_spikes({vals}, window={w}, factor={f}): expected {expected}, observed {got!r}. Index i is a spike "
                f"when values[i] is not finite or values[i] > factor * mean(values[i-window : i]) (the window points "
                f"BEFORE i, not i itself); indices below window are never reported. Check {FILE}."
            )

    def test_baseline_excludes_the_point(self):
        fs = C("find_spikes")
        # with i excluded: 4 > 2 * mean(1, 1) -> spike; with i included it would be 4 > 2 * mean(1, 4) = 5 -> no spike
        got = fs([1, 1, 4], 2, 2.0)
        assert list(got) == [2], (
            f"find_spikes([1, 1, 4], 2, 2.0): the baseline for index 2 is mean(1, 1) = 1, so 4 > 2 is a spike; observed "
            f"{got!r} (an empty result means the point itself was in its baseline). Check {FILE}."
        )
        with pytest.raises(ValueError):
            fs([1, 2, 3], 0, 2.0)

    def test_reading_a_synthetic_log(self, tmp_path):
        ma, fs = C("moving_average"), C("find_spikes")
        path = tmp_path / "train.jsonl"
        synthetic_log(path)
        recs = read_jsonl(path)
        losses = [r["loss"] for r in recs]
        dts = [r["dt_ms"] for r in recs]
        assert fs(dts, 10, 5.0) == [30], (
            f"dt_ms is 100 everywhere except 1000 at step 30: find_spikes(dt_ms, 10, 5.0) should be [30]; observed "
            f"{fs(dts, 10, 5.0)}. Check {FILE}."
        )
        spikes = fs(losses, 5, 1.5)
        assert spikes[:2] == [45, 50], (
            f"loss spikes to 9.0 at step 45 and becomes nan from step 50: the first two flagged steps of "
            f"find_spikes(loss, 5, 1.5) should be 45 and 50; observed {spikes[:4]}. Check {FILE}."
        )
        assert spikes == [45] + list(range(50, 60)), f"every nan step is flagged; observed {spikes}"
        sm = ma(losses[:44], 2)
        assert all(abs(a - b) < 0.35 for a, b in zip(sm[1:], [4.0 + 3.0 * (math.exp(-s / 8) + math.exp(-(s - 1) / 8)) for s in range(1, 44)])), (
            "a window of 2 cancels the +-0.3 zigzag: the smoothed loss should follow the clean curve"
        )
        assert "*" in text_plot(sm), "the provided text_plot should draw the smoothed curve"
