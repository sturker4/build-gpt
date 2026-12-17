"""Module 09 warm-up rep (from memory): Module 08's LayerNorm.

Write this from memory, without opening your Module 08 file or notebook, and without
importing anything from your model package (a test checks that this file does not).
PyTorch's ready-made layer norm is not allowed either: the tests block it while your code
runs and use it as the oracle. Aim for 10 minutes.

-----------------------------------------------------------------------------------------
class LayerNorm(nn.Module)
    __init__(self, ndim: int, bias: bool = True, eps: float = 1e-5)
        self.weight: nn.Parameter of shape (ndim,), initialized to ones
        self.bias:   nn.Parameter of shape (ndim,), initialized to zeros, or None when
                     bias=False (then only `weight` is registered)
        keep eps for forward
    forward(self, x: Tensor) -> Tensor
        x: (..., ndim). Same shape and dtype out. For every position separately, over its
        ndim features: subtract the mean, divide by sqrt(biased variance + eps), then
        multiply by weight and add bias (no shift when bias is None).
    Examples (weight ones, bias zeros, eps 1e-5):
        LayerNorm(4)(tensor([1., 2., 3., 4.])) ~= [-1.3416, -0.4472, 0.4472, 1.3416]
        LayerNorm(4)(tensor([5., 5., 5., 5.])) == [0., 0., 0., 0.]
-----------------------------------------------------------------------------------------
"""

import torch
import torch.nn as nn

# Write your code below this line.

class LayerNorm(nn.Module):
  def __init__(self, ndim: int, bias: bool = True, eps: float = 1e-5):
    super().__init__()
    self.weight = nn.Parameter(torch.ones(ndim))
    self.bias = nn.Parameter(torch.zeros(ndim)) if bias else None
    self.eps = eps
    self.isbias = bias

  def forward(self, x):
    mean = x.mean(-1, keepdim=True)
    var = x.var(-1, correction=0, keepdim=True)

    normed = (x-mean)/torch.sqrt(var + self.eps)
    return normed * self.weight + self.bias if self.isbias else normed * self.weight
