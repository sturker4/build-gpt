"""Module 12 — number formats and mixed precision: bf16 by hand, autocast, TF32.

YOU write the three functions below the marker, including the ``def`` lines. This
docstring is the CONTRACT. notebook §4 (Task 1) and §5 (Task 2) explain every piece with
examples; Task 3 then uses ``autocast_ctx`` inside your Trainer (mygpt/train/loop.py).

-----------------------------------------------------------------------------------------
round_to_bf16(x: Tensor) -> Tensor                                             [Task 1]
    x: a float32 tensor of any shape, finite values only.
    Returns a float32 tensor of the same shape holding, element by element, the bfloat16
    value nearest to x (round to nearest; on an exact tie, the candidate whose last kept
    bit is 0, "round half to even"), stored back as float32 (so its low 16 bits are 0).
    Rules:
      - compute it from the BITS of x, with integer arithmetic (notebook §4 shows how to
        look at a float's bits);
      - do not convert to bfloat16 in this function (the word bfloat16 must not appear in
        its source; the tests use ``x.to(torch.bfloat16)`` as the oracle);
      - raise TypeError if x.dtype is not torch.float32;
      - do not modify x.
    Examples (float32 in, float32 out):
        round_to_bf16(tensor([1/3]))            -> tensor([0.333984375])   (0x3EAAAAAB -> 0x3EAB0000)
        round_to_bf16(tensor([1 + 2**-8]))      -> tensor([1.0])           (a tie; 0x3F80 is even)
        round_to_bf16(tensor([1 + 3 * 2**-8]))  -> tensor([1.015625])      (a tie; 0x3F81 is odd -> up)
        round_to_bf16(tensor([-2.0]))           -> tensor([-2.0])          (already exact)

autocast_ctx(device: str, dtype: str) -> context manager                       [Task 2]
    device: a device string such as "cpu", "cuda" or "cuda:0".
    dtype:  the config string cfg.dtype: "float32" or "bfloat16".
    Returns an object to use in a ``with`` statement:
      - "float32":  a context that changes nothing (no autocast);
      - "bfloat16": PyTorch's autocast to bfloat16 for the device's TYPE ("cuda" for
        "cuda:0", "cpu" for "cpu"; notebook §5);
      - anything else (e.g. "float16", "bf16", "fp32", torch.bfloat16): raise ValueError
        naming the two allowed strings.
    Example:
        with autocast_ctx("cpu", "bfloat16"):
            torch.nn.Linear(4, 4)(torch.ones(1, 4)).dtype      # torch.bfloat16
        autocast_ctx("cuda:0", "bfloat16").device              # "cuda"

configure_matmul_precision(device: str) -> str                                 [Task 2]
    On a CUDA device (device type "cuda"), set PyTorch's global float32 matmul precision
    to "high", which lets float32 matrix multiplications outside autocast use TF32 (notebook
    §5). On any other device, change nothing (CPU runs must stay bit-identical to Module
    11). Returns the global setting after the call ("high" on CUDA; on CPU whatever it
    was, normally "highest").
    Example: configure_matmul_precision("cpu") -> "highest";
             configure_matmul_precision("cuda:1") -> "high" (works even without a GPU: it
             only sets a global flag).
    Task 3: your Trainer calls it once, as precision.configure_matmul_precision(self.device).

Allowed: torch, contextlib.
-----------------------------------------------------------------------------------------
"""

from __future__ import annotations

import contextlib

import torch

# Write your code below this line.

def round_to_bf16(x: Tensor) -> Tensor:
  if not x.dtype == torch.float32:
    raise TypeError

  bits = x.view(torch.int32)
  bits = bits + 0x7FFF + ((bits >> 16) & 1)
  bits = bits & -65536

  return bits.view(torch.float32)

def autocast_ctx(device: str, dtype: str):
  if dtype == "float32":
      return contextlib.nullcontext()
  if dtype == "bfloat16":
      return torch.autocast(device_type=torch.device(device).type, dtype=torch.bfloat16)
  raise ValueError(f'dtype must be "float32" or "bfloat16", got {dtype!r}')

def configure_matmul_precision(device: str):
  if torch.device(device).type == "cuda":
    torch.set_float32_matmul_precision("high")
  
  return torch.get_float32_matmul_precision()
