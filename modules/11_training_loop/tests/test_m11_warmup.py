"""Module 11 warm-up rep (Task 0): next_window from memory (mygpt/warmups/m11_next_window.py).

Expected values are written out by hand from the walk on tokens 0..39 (Module 10 §7, "The
walk"), where every token's value equals its position, so a window can be read off directly.
"""

import ast
import inspect

import pytest
import torch

from mygpt_support.testing import learner_attr

MOD = "mygpt.warmups.m11_next_window"
TOK = torch.arange(40)


def next_window(*args, **kwargs):
    return learner_attr(MOD, "next_window", "M11 warm-up")(*args, **kwargs)


def r(a, b):
    return list(range(a, b))


class TestWarmup:
    def test_written_from_memory(self):
        next_window(TOK, 0, 2, 4)  # must exist and run
        import mygpt.warmups.m11_next_window as m

        # only real import statements count (docstrings and comments are ignored)
        found = []
        for node in ast.walk(ast.parse(inspect.getsource(m))):
            if isinstance(node, ast.Import):
                found += [a.name for a in node.names if a.name.split(".")[0] == "mygpt"]
            elif isinstance(node, ast.ImportFrom) and node.level == 0 and (node.module or "").split(".")[0] == "mygpt":
                found.append(node.module)
            elif isinstance(node, ast.ImportFrom) and node.level > 0:
                found.append("." * node.level + (node.module or ""))
        assert not found, (
            f"the warm-up must not import from the mygpt package (found imports of: {found}); write it from "
            f"memory."
        )

    def test_first_window(self):
        x, y, p = next_window(TOK, 0, 2, 4)
        assert x.shape == (2, 4) and y.shape == (2, 4), (
            f"expected x, y of shape (B, T) = (2, 4); observed {tuple(x.shape)}, {tuple(y.shape)}."
        )
        assert x.dtype == torch.int64 and y.dtype == torch.int64, f"expected int64; observed {x.dtype}, {y.dtype}"
        assert x.tolist() == [r(0, 4), r(4, 8)] and y.tolist() == [r(1, 5), r(5, 9)], (
            f"position 0, B=2, T=4: expected x = [[0..3], [4..7]], y = [[1..4], [5..8]]; observed x = {x.tolist()}, "
            f"y = {y.tolist()}."
        )
        assert p == 8, f"the next window starts B*T = 8 tokens later; observed new_position {p}."

    def test_middle_and_wrap(self):
        x, y, p = next_window(TOK, 16, 2, 4)
        assert x.tolist() == [r(16, 20), r(20, 24)] and p == 24, (
            f"position 16: expected x = [[16..19], [20..23]] and new_position 24; observed {x.tolist()}, {p}"
        )
        x, y, p = next_window(TOK, 24, 2, 4)
        assert y.tolist() == [r(25, 29), r(29, 33)], f"position 24: expected y = [[25..28], [29..32]]; observed {y.tolist()}"
        assert p == 0, (
            f"after the window at 24 the next start would be 32, and a batch there needs tokens 32..40 (41 > 40 "
            f"tokens), so new_position must wrap to 0; observed {p}."
        )

    def test_exact_fit_does_not_wrap_early(self):
        tok = torch.arange(17)  # B*T + 1 = 9: windows at 0 and 8 both fit exactly
        _, _, p = next_window(tok, 0, 2, 4)
        assert p == 8, f"17 tokens: a window at 8 uses tokens 8..16, which fit; new_position must be 8, observed {p}"
        _, y, p = next_window(tok, 8, 2, 4)
        assert y[-1, -1].item() == 16 and p == 0, f"the window at 8 ends with target 16 and wraps; observed {y.tolist()}, {p}"

    def test_window_that_does_not_fit_raises(self):
        with pytest.raises(ValueError):
            next_window(TOK, 32, 2, 4)
