"""Module 11 warm-up rep (from memory): one step of Module 10's sequential loader walk.

Write this from memory, without opening your Module 10 files or notebook, and without
reusing your data package: a test checks that this file has no import statement naming
the mygpt package. Aim for 10 minutes. It is the single-process, single-shard core of
DataLoaderLite.next_batch, written as a pure function: the position goes in and comes out.

-----------------------------------------------------------------------------------------
next_window(tokens: Tensor, position: int, B: int, T: int) -> tuple[Tensor, Tensor, int]
    tokens:   1-D int64 tensor, a token stream of length L.
    position: where this batch starts (an int, 0 <= position).
    Returns (x, y, new_position):
        x  (B, T) int64: the B*T tokens starting at `position`, row after row;
        y  (B, T) int64: the same window shifted one token to the right (each x[b, t]'s
           next token);
        new_position: position + B*T, except that it becomes 0 when a batch starting
           there would not fit (it needs B*T + 1 tokens).
    If the batch at `position` itself does not fit, raise ValueError.
    Example: tokens = torch.arange(40), B = 2, T = 4:
        next_window(tokens, 0, 2, 4)  -> x = [[0,1,2,3],[4,5,6,7]], y = [[1,2,3,4],[5,6,7,8]], 8
        next_window(tokens, 24, 2, 4) -> x = [[24..27],[28..31]], y ends with 32, new_position 0
            (a batch at 32 would need token 40)
        next_window(tokens, 32, 2, 4) -> ValueError
-----------------------------------------------------------------------------------------
"""

import torch

# Write your code below this line.

def next_window(tokens, position, B, T):
  if position + B*T+1 > len(tokens):
    raise ValueError 
  xs = tokens[position:position+B*T].view(B, T)
  ys = tokens[position+1:position+B*T+1].view(B, T)
  position += B*T
  if position + B*T+1 > len(tokens):
    position = 0 
  return xs, ys, position
