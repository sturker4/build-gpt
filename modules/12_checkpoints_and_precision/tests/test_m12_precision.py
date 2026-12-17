"""Module 12 tests for mygpt/train/precision.py (Tasks 1 and 2).

Where the expected values come from:
1. round_to_bf16: hand-worked bit patterns (notebook §4: 1/3 = 0x3EAAAAAB -> 0x3EAB0000, two
   exact ties), then PyTorch's own float32 -> bfloat16 conversion (``x.to(torch.bfloat16)``,
   round to nearest even) as the oracle on 200,000 values spread over 2**-100 .. 2**100,
   both signs, plus constructed ties. PyTorch version as installed (2.14.0 when written).
2. autocast_ctx / configure_matmul_precision: PyTorch's documented state queries
   (torch.is_autocast_enabled, torch.get_autocast_dtype, torch.get_float32_matmul_precision)
   and the dtype of an nn.Linear output inside the context.
"""

from __future__ import annotations

import inspect
import warnings

import pytest
import torch

from mygpt_support.testing import learner_attr



def P(name):
    return learner_attr("mygpt.train.precision", name, "M12")


def bits(t):
    return [f"0x{v & 0xFFFFFFFF:08X}" for v in t.view(torch.int32).tolist()]


# ── Task 1 ────────────────────────────────────────────────────────────────────────────


class TestRoundToBf16:
    def test_hand_examples(self):
        r = P("round_to_bf16")
        x = torch.tensor([1 / 3, 1 + 2**-8, 1 + 3 * 2**-8, -2.0, 0.0], dtype=torch.float32)
        before = x.clone()
        y = r(x)
        assert isinstance(y, torch.Tensor) and y.dtype == torch.float32 and y.shape == x.shape, (
            f"round_to_bf16 must return a float32 tensor of the input's shape; observed "
            f"{type(y).__name__} {getattr(y, 'dtype', None)} {tuple(getattr(y, 'shape', ()))}."
        )
        expected = [0.333984375, 1.0, 1.015625, -2.0, 0.0]
        assert y.tolist() == expected, (
            f"inputs [1/3, 1 + 2**-8 (tie), 1 + 3*2**-8 (tie), -2, 0]: expected {expected}\n"
            f"  observed {y.tolist()}\n  bits in {bits(x)}\n  bits out {bits(y)}\n"
            f"  (0.33203125 for 1/3 means the low bits were cut off instead of rounded; 1.0078125 for the first tie "
            f"means ties were rounded up instead of to even)."
        )
        assert torch.equal(x, before), "round_to_bf16 must not modify its input"

    def test_matches_torch_bfloat16_everywhere(self):
        r = P("round_to_bf16")
        g = torch.Generator().manual_seed(12)
        mant = 1 + torch.rand(200_000, generator=g)
        expo = torch.randint(-100, 101, (200_000,), generator=g).float()
        sign = torch.where(torch.rand(200_000, generator=g) < 0.5, -1.0, 1.0)
        x = (sign * mant * torch.pow(2.0, expo)).float()
        # exact ties: the low 16 bits are exactly 0x8000
        ties = (torch.randint(0x0080, 0x7F00, (2000,), generator=g, dtype=torch.int32) << 16) | 0x8000  # positive normals
        x = torch.cat([x, ties.view(torch.float32), -ties.view(torch.float32)]).reshape(102, -1)
        y = r(x)
        want = x.to(torch.bfloat16).float()
        bad = (y != want).nonzero()
        if len(bad):
            i = tuple(bad[0].tolist())
            raise AssertionError(
                f"{len(bad)} of {x.numel()} values differ from x.to(torch.bfloat16). First: input {x[i].item()!r} "
                f"({bits(x[i].reshape(1))[0]}): expected {want[i].item()!r} ({bits(want[i].reshape(1))[0]}), observed "
                f"{y[i].item()!r} ({bits(y[i].reshape(1))[0]}). Shape {tuple(x.shape)} must work too. "
                f""
            )
        assert y.shape == x.shape

    def test_bits_not_conversion_and_type_check(self):
        r = P("round_to_bf16")
        src = inspect.getsource(r)
        assert "bfloat16" not in src, (
            f"round_to_bf16 must do the rounding with integer bit operations, not by converting to bfloat16 "
            f"(the word bfloat16 appears in its source)."
        )
        try:
            r(torch.tensor([1.0], dtype=torch.float64))
        except TypeError:
            return
        pytest.fail(
            f"round_to_bf16 on a float64 tensor must raise TypeError (its bits are a different layout: 64 bits, 11 "
            f"exponent bits); it returned without an error. Check x.dtype first."
        )


# ── Task 2 ────────────────────────────────────────────────────────────────────────────


class TestAutocastCtx:
    def test_float32_changes_nothing(self):
        ctx = P("autocast_ctx")("cpu", "float32")
        lin = torch.nn.Linear(4, 3)
        with ctx:
            on = torch.is_autocast_enabled("cpu")
            out = lin(torch.ones(2, 4))
        assert not on and out.dtype == torch.float32, (
            f'autocast_ctx("cpu", "float32") must change nothing: observed autocast enabled = {on}, Linear output '
            f"{out.dtype}."
        )

    def test_bfloat16_on_cpu(self):
        ctx = P("autocast_ctx")("cpu", "bfloat16")
        lin = torch.nn.Linear(4, 3)
        with ctx:
            on, dt = torch.is_autocast_enabled("cpu"), torch.get_autocast_dtype("cpu")
            out = lin(torch.ones(2, 4))
        assert on and dt == torch.bfloat16 and out.dtype == torch.bfloat16, (
            f'inside autocast_ctx("cpu", "bfloat16") CPU autocast must be on with dtype bfloat16 and a Linear must '
            f"output bfloat16; observed enabled {on}, dtype {dt}, output {out.dtype}. (Enabled False usually means the "
            f'device_type was not "cpu".)'
        )
        assert not torch.is_autocast_enabled("cpu"), "autocast must be off again after the with block"
        assert lin.weight.dtype == torch.float32, "autocast must not change the weights' dtype"

    def test_device_type_not_device(self):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")  # "CUDA is not available ... Disabling autocast" on a laptop
            ctx = P("autocast_ctx")("cuda:0", "bfloat16")
        assert isinstance(ctx, torch.autocast), (
            f'autocast_ctx(..., "bfloat16") must return a torch.autocast object; observed {type(ctx).__name__}. '
            f""
        )
        assert ctx.device == "cuda" and ctx.fast_dtype == torch.bfloat16, (
            f'autocast_ctx("cuda:0", "bfloat16") must use device_type "cuda" (the TYPE of the device, without the '
            f'index) and dtype bfloat16; observed device {ctx.device!r}, dtype {ctx.fast_dtype}.'
        )

    @pytest.mark.parametrize("bad", ["float16", "bf16", "fp32", "Float32", torch.bfloat16],
                             ids=["float16", "bf16", "fp32", "Float32", "torch.bfloat16"])
    def test_unknown_dtype_raises(self, bad):
        f = P("autocast_ctx")
        try:
            f("cpu", bad)
        except ValueError:
            return
        pytest.fail(
            f'autocast_ctx("cpu", {bad!r}) must raise ValueError: only the two strings "float32" and "bfloat16" are '
            f"allowed (compare with them and raise for everything else). It returned without an error. "
            f""
        )

    def test_matmul_precision(self):
        f = P("configure_matmul_precision")
        start = torch.get_float32_matmul_precision()
        try:
            torch.set_float32_matmul_precision("highest")
            got = f("cpu")
            now = torch.get_float32_matmul_precision()
            assert got == "highest" and now == "highest", (
                f'configure_matmul_precision("cpu") must leave the CPU at "highest" (CPU runs stay bit-identical to '
                f"Module 11) and return it; returned {got!r}, global setting now {now!r}."
            )
            got = f("cuda:1")
            now = torch.get_float32_matmul_precision()
            assert got == "high" and now == "high", (
                f'configure_matmul_precision("cuda:1") must call torch.set_float32_matmul_precision("high") (it only '
                f"sets a flag, so it works without a GPU) and return the new setting; returned {got!r}, global setting "
                f"now {now!r}."
            )
        finally:
            torch.set_float32_matmul_precision(start)
