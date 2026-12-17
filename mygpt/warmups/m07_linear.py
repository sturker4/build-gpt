"""Module 07 warm-up rep (from memory): your Module 04 linear layer.

Write this from memory, without opening your Module 04 file or notebook, and without
importing it (a test checks that this file never names the Module 04 module or its
package). This file is also the one place in Module 07 where the built-in linear layer is
NOT allowed: a test scans the text, comments included, for its name. Aim for 10 minutes.
notebook §3 then explains why the built-in layer, which you may use from now on, stores
its weight the other way round.

-----------------------------------------------------------------------------------------
class Linear(nn.Module)
    __init__(self, fan_in: int, fan_out: int, bias: bool = True)
        self.weight: nn.Parameter of shape (fan_in, fan_out), float32, initialized as
                     torch.randn(fan_in, fan_out) / sqrt(fan_in)   (global RNG)
        self.bias:   nn.Parameter of shape (fan_out,), zeros   -- or None if bias=False
    forward(self, x) -> Tensor
        x: (..., fan_in) float  ->  x @ weight + bias, shape (..., fan_out)
        (no bias term when bias is None). Works for (N, fan_in) and (B, T, fan_in).
    Example: Linear(30, 200).weight.shape == (30, 200); Linear(3, 2, bias=False).bias is None;
        Linear(2, 3) with weight [[1, 2, 3], [4, 5, 6]] and zero bias maps [1, 1] to [5, 7, 9].
-----------------------------------------------------------------------------------------
"""

import math

import torch
import torch.nn as nn

# Write your code below this line.

class Linear(nn.Module):
  
  def __init__(self, fan_in, fan_out, bias = True):
    super().__init__()
    self.weight = nn.Parameter(torch.randn(fan_in, fan_out) / math.sqrt(fan_in))
    self.bias = nn.Parameter(torch.zeros(fan_out)) if bias else None
  
  def forward(self, x):
    return x @ self.weight if self.bias is None else (x @ self.weight + self.bias)
