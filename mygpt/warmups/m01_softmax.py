"""Module 01 warm-up rep — softmax from memory (YOURS to write).

Rewrite Module 00's softmax without looking at your old file. Name and signature are
the same as in Module 00.

CONTRACT
========

softmax(x, dim) -> Tensor
    x:   a float tensor of any shape.
    dim: the dimension whose entries compete (may be negative, e.g. -1 = last).
    Returns a tensor of the same shape and dtype as x, every entry in (0, 1], with
    entries along ``dim`` summing to 1 (Module 00's softmax along ``dim``).
    Must stay finite for inputs near 1000.

Rules: any ``torch`` tensor operation is allowed EXCEPT PyTorch's own ready-made softmax
in any form (function, tensor method, ``nn`` class, or anything from ``torch.nn``'s
helper submodule). A test scans this file's text for those names, as in Module 00.

Example:
    >>> softmax(torch.tensor([1.0, 2.0, 3.0]), dim=0)
    tensor([0.0900, 0.2447, 0.6652])
"""

import torch

# Write your code below this line.

from torch import Tensor

def softmax(tokens: Tensor, dim: int):
    tokens_shifted = tokens - tokens.max(dim=dim, keepdim=True).values
    exps = torch.exp(tokens_shifted)
    final = exps / exps.sum(dim=dim, keepdim=True)
    return final
