"""Module 10 warm-up rep (Task 0): get_batch from memory (mygpt/warmups/m10_get_batch.py).

Same contract as Module 00's get_batch. Expected behavior is checked through invariants
(shift property, contiguous slices, legal start range, determinism), not by comparing
with any implementation.
"""

import inspect

import torch

from mygpt_support.testing import learner_attr

MOD = "mygpt.warmups.m10_get_batch"
TOKENS = torch.arange(100, 150)  # 50 tokens with values 100..149, so value - 100 == position


def get_batch(*args, **kwargs):
    return learner_attr(MOD, "get_batch", "M10 warm-up")(*args, **kwargs)


class TestWarmup:
    def test_written_from_memory(self):
        import mygpt.warmups.m10_get_batch as m

        src = inspect.getsource(m)
        for word in ("foundations", "m02_get_batch"):
            assert word not in src, (
                "the warm-up must be written from memory in this file, not imported from Module 00 or 02 "
                f"(mygpt/warmups/m10_get_batch.py mentions {word!r})."
            )
        get_batch(TOKENS, 4, 2, torch.Generator().manual_seed(0))  # must exist and run

    def test_shapes_dtype_and_shift(self):
        x, y = get_batch(TOKENS, block_size=8, batch_size=4, generator=torch.Generator().manual_seed(0))
        assert x.shape == (4, 8) and y.shape == (4, 8), (
            f"expected x, y of shape (B, T) = (4, 8); observed {tuple(x.shape)}, {tuple(y.shape)}."
        )
        assert x.dtype == torch.int64 and y.dtype == torch.int64, f"expected int64, observed {x.dtype}, {y.dtype}"
        assert torch.equal(y[:, :-1], x[:, 1:]) and torch.equal(y[:, -1], x[:, -1] + 1), (
            f"y must be x shifted by one token.\n  x =\n{x}\n  y =\n{y}\n"
        )
        diffs = x[:, 1:] - x[:, :-1]
        assert torch.equal(diffs, torch.ones_like(diffs)), f"rows of x must be contiguous slices of tokens:\n{x}"

    def test_start_range_is_exactly_legal(self):
        L, T = 50, 8
        seen = set()
        for seed in range(40):
            x, _ = get_batch(TOKENS, block_size=T, batch_size=16, generator=torch.Generator().manual_seed(seed))
            starts = (x[:, 0] - 100).tolist()
            assert min(starts) >= 0 and max(starts) <= L - T - 1, (
                f"start positions must lie in 0..{L - T - 1}; observed {starts} (seed {seed})."
            )
            seen.update(starts)
        missing = sorted(set(range(L - T)) - seen)
        assert not missing, (
            f"legal starts never drawn over 640 draws: {missing}; the range 0..{L - T - 1} must be fully reachable. "
            f""
        )

    def test_deterministic_with_seed(self):
        x1, y1 = get_batch(TOKENS, 8, 4, torch.Generator().manual_seed(123))
        x2, y2 = get_batch(TOKENS, 8, 4, torch.Generator().manual_seed(123))
        assert torch.equal(x1, x2) and torch.equal(y1, y2), "same seed must give the same batch; pass generator= to randint"
        x3, _ = get_batch(TOKENS, 8, 4, torch.Generator().manual_seed(124))
        assert not torch.equal(x1, x3), "seed 124 gave the same batch as seed 123; randomness seems unused"
