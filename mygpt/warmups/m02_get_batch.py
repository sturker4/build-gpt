"""Module 02 warm-up rep (from memory): get_batch.

Write this from memory, without opening your Module 00 file or notebook. Do not import
it from Module 00 either: a test checks that this file never mentions that package
(the word starting with "found..."), so keep it out of comments too.
If you get stuck for more than ~15 minutes, look back, close it, and write it again.

-----------------------------------------------------------------------------------------
get_batch(tokens: Tensor, block_size: int, batch_size: int, generator: torch.Generator) -> tuple[Tensor, Tensor]
    tokens: 1-D int64 tensor of length L (a token stream).
    Returns ``(x, y)``, each of shape (batch_size, block_size) = (B, T), dtype int64.
    Row b of x is a window of T consecutive tokens starting at a random position of
    ``tokens``; row b of y is the same window shifted by one, so ``y[b, t]`` is the
    token that follows ``x[b, t]``. Every start that leaves room for y's window can occur,
    and no other. All randomness comes from ``generator``: same seed -> same batch.
    Example: tokens = tensor([10, 11, 12, 13, 14]), block_size = 3: the only legal starts
    are 0 and 1; a start of 1 gives x row [11, 12, 13] and y row [12, 13, 14].
-----------------------------------------------------------------------------------------
"""

import torch
from torch import Tensor

# Write your code below this line.
generator = torch.Generator().manual_seed(42)

def get_batch(tokens: Tensor, block_size: int, batch_size: int, generator: torch.Generator):
  pos = torch.randint(len(tokens) - block_size, (batch_size,), generator=generator)
  x = torch.stack([tokens[i : i + block_size] for i in pos])
  y = torch.stack([tokens[i + 1 : i + block_size + 1] for i in pos])
  return x, y
