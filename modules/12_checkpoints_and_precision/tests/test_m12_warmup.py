"""Module 12 warm-up rep (Task 0): get_lr from memory (mygpt/warmups/m12_get_lr.py).

Expected values are worked out by hand from the formula in the contract (the same
schedule as build-nanogpt train_gpt2.py L353-364, Module 11 Task 4), with round numbers:
warmup 10, max_steps 110, max_lr 1e-3, min_lr 1e-4.
"""

import ast
import inspect
import math

import pytest

from mygpt_support.testing import learner_attr

MOD = "mygpt.warmups.m12_get_lr"
ARGS = (10, 110, 1e-3, 1e-4)


def get_lr(*args, **kwargs):
    return learner_attr(MOD, "get_lr", "M12 warm-up")(*args, **kwargs)


class TestWarmup:
    def test_written_from_memory(self):
        get_lr(0, *ARGS)  # must exist and run
        import mygpt.warmups.m12_get_lr as m

        found = []
        for node in ast.walk(ast.parse(inspect.getsource(m))):
            if isinstance(node, ast.Import):
                found += [a.name for a in node.names if a.name.split(".")[0] == "mygpt"]
            elif isinstance(node, ast.ImportFrom) and (node.level > 0 or (node.module or "").split(".")[0] == "mygpt"):
                found.append("." * node.level + (node.module or ""))
        assert not found, (
            f"the warm-up must not import from the mygpt package (found imports of: {found}); write it from "
            f"memory."
        )

    def test_warmup(self):
        got = [get_lr(s, *ARGS) for s in (0, 4, 9)]
        assert got == pytest.approx([1e-4, 5e-4, 1e-3], rel=1e-12), (
            f"warmup 10, max_lr 1e-3: steps 0, 4, 9 should get 1e-3 * (step + 1) / 10 = 1e-4, 5e-4, 1e-3; observed "
            f"{got}."
        )

    def test_cosine_and_after(self):
        mid = get_lr(60, *ARGS)
        assert mid == pytest.approx(5.5e-4, rel=1e-12), (
            f"step 60 is halfway through the decay (r = 50/100): expected (1e-3 + 1e-4) / 2 = 5.5e-4; observed {mid}. "
            f""
        )
        q = get_lr(35, *ARGS)
        expected = 1e-4 + 0.5 * (1 + math.cos(math.pi * 0.25)) * 9e-4
        assert q == pytest.approx(expected, rel=1e-12), f"step 35 (r = 0.25): expected {expected:.6e}, observed {q}"
        ends = [get_lr(s, *ARGS) for s in (10, 110, 111, 5000)]
        assert ends == pytest.approx([1e-3, 1e-4, 1e-4, 1e-4], rel=1e-12), (
            f"steps 10, 110, 111, 5000: expected max_lr at the start of the decay, then min_lr; observed {ends}. "
            f""
        )
        assert type(mid) is float, f"get_lr must return a Python float; observed {type(mid).__name__}"
