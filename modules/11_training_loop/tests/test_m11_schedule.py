"""Module 11 tests for mygpt/train/schedule.py (get_lr; Task 4).

Oracle: build-nanogpt train_gpt2.py get_lr (lines 353-364, commit 6104ab1), executed
privately on the GPT-3-small recipe; the values are in fixtures/m11_upstream_goldens.json
("get_lr_recipe") and worked out by hand here (warmup 715, max_steps 19073, max_lr 6e-4,
min_lr 6e-5):
    step 0      6e-4 * 1 / 715                 = 8.3916e-7   (warmup never starts at 0)
    step 357    6e-4 * 358 / 715               = 3.00420e-4
    step 714    6e-4 * 715 / 715               = 6e-4        (last warmup step reaches the peak)
    step 715    r = 0, factor 1                = 6e-4
    step 9894   r = 9179 / 18358 = 0.5, factor 0.5 -> 6e-5 + 0.5 * 5.4e-4 = 3.3e-4
    step 19073  r = 1, factor 0                = 6e-5
    step 30000  past max_steps                 = 6e-5
A small schedule (warmup 3, max_steps 5, max_lr 1e-3, min_lr 1e-4), also by hand:
    steps 0, 1, 2 -> 1e-3/3, 2e-3/3, 1e-3; step 3 -> r = 0 -> 1e-3;
    step 4 -> r = 0.5 -> 1e-4 + 0.5 * 9e-4 = 5.5e-4; step 5 -> 1e-4; step 6 and 100 -> 1e-4.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from types import SimpleNamespace

import pytest

from mygpt_support.testing import learner_attr

GOLD = json.loads((Path(__file__).parent / "fixtures" / "m11_upstream_goldens.json").read_text())
RECIPE = SimpleNamespace(warmup_steps=715, max_steps=19073, max_lr=6e-4, min_lr=6e-5)
SMALL = SimpleNamespace(warmup_steps=3, max_steps=5, max_lr=1e-3, min_lr=1e-4)
HAND = {0: 6e-4 / 715, 357: 6e-4 * 358 / 715, 714: 6e-4, 715: 6e-4, 9894: 3.3e-4, 19073: 6e-5, 30000: 6e-5}


def get_lr(step, cfg):
    return learner_attr("mygpt.train.schedule", "get_lr", "M11")(step, cfg)


class TestGetLR:
    def test_recipe_points_match_upstream(self):
        for s, expected in GOLD["get_lr_recipe"].items():
            got = get_lr(int(s), RECIPE)
            assert got == pytest.approx(expected, rel=1e-9, abs=1e-15), (
                f"get_lr({s}) with the GPT-3-small recipe: expected {expected:.6e} (build-nanogpt), observed "
                f"{got:.6e}."
            )
            assert got == pytest.approx(HAND[int(s)], rel=1e-9)

    def test_warmup_starts_above_zero_and_is_linear(self):
        lr0, lr1, lr2 = (get_lr(s, RECIPE) for s in (0, 1, 2))
        assert lr0 > 0, (
            f"get_lr(0) = {lr0}: the first step must already move the weights (max_lr / warmup_steps = 8.39e-7). "
            f""
        )
        assert lr1 - lr0 == pytest.approx(lr0, rel=1e-9) and lr2 - lr1 == pytest.approx(lr0, rel=1e-9), (
            f"warmup must rise by max_lr / warmup_steps per step; observed {lr0:.4e}, {lr1:.4e}, {lr2:.4e}"
        )

    def test_small_schedule_by_hand(self):
        hand = {0: 1e-3 / 3, 1: 2e-3 / 3, 2: 1e-3, 3: 1e-3, 4: 5.5e-4, 5: 1e-4, 6: 1e-4, 100: 1e-4}
        got = {s: get_lr(s, SMALL) for s in hand}
        bad = {s: (got[s], hand[s]) for s in hand if not math.isclose(got[s], hand[s], rel_tol=1e-9)}
        assert not bad, f"warmup 3, max_steps 5: (observed, expected) per step: {bad}."

    def test_monotone_decay_and_float(self):
        lrs = [get_lr(s, RECIPE) for s in range(715, 19074, 97)]
        assert all(a >= b for a, b in zip(lrs, lrs[1:])), "after warmup the learning rate must never increase"
        assert all(6e-5 - 1e-15 <= v <= 6e-4 + 1e-15 for v in lrs), "the cosine part must stay within [min_lr, max_lr]"
        assert type(get_lr(100, RECIPE)) is float, "get_lr must return a Python float"
