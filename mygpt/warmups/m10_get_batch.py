"""Module 10 warm-up rep (from memory): get_batch, one more time.

Write this from memory, without opening your Module 00 or Module 02 files. Do not import
it from them either: a test checks that this file mentions neither package (the word
starting with "found..." and the name of the Module 02 warm-up file), so keep them out of
comments too. Aim for 10 minutes. notebook §3 then contrasts this RANDOM sampler with the
SEQUENTIAL loader you build in this module.

-----------------------------------------------------------------------------------------
get_batch(tokens: Tensor, block_size: int, batch_size: int, generator: torch.Generator) -> tuple[Tensor, Tensor]
    tokens: 1-D int64 tensor of length L (a token stream).
    Returns ``(x, y)``, each of shape (batch_size, block_size) = (B, T), dtype int64.
    Each row of x is a window of block_size consecutive tokens at a random start; the
    same row of y is that window shifted one token later. Every start whose window and
    shifted targets fit inside ``tokens`` can occur, and no other. The randomness comes
    from ``generator``, so the same seed gives the same batch.
    Example: tokens = tensor([10, 11, 12, 13, 14]), block_size = 3: the only legal starts
    are 0 and 1; a start of 1 gives x row [11, 12, 13] and y row [12, 13, 14].
-----------------------------------------------------------------------------------------
"""

import torch
from torch import Tensor
# Write your code below this line.

def get_batch(tokens: Tensor, block_size: int, batch_size: int, generator: torch.Generator):
  token_len = len(tokens)
  rng = token_len - block_size
  lstx = []
  lsty = []
  
  for _ in range(batch_size):
    start = torch.randint(0, rng, (1,), generator=generator).item() 
    lstx.append(tokens[start:start+block_size])
    lsty.append(tokens[start+1:start+block_size+1])

  return torch.stack(lstx), torch.stack(lsty)
