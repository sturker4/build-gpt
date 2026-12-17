"""Module 08 warm-up rep (from memory): Module 07's single-head causal attention.

Write this from memory, without opening your Module 07 file or notebook, and without
importing anything from your model package (a test checks that this file does not). The
library's fused attention function is not allowed here either: the tests block it while
your code runs. Aim for 10-15 minutes.

-----------------------------------------------------------------------------------------
causal_attention_single_head(q: Tensor, k: Tensor, v: Tensor) -> Tensor
    q, k, v: float tensors of shape (B, T, hs) each (same shape, same dtype).
    Returns y of shape (B, T, hs), same dtype, where for every batch element and query
    position t:
        scores[t, s] = (q[t] . k[s]) / sqrt(hs)
        weights[t, :] = softmax over s of scores[t, :], every s > t receiving exactly 0
        y[t] = sum over s of weights[t, s] * v[s]
    The causal mask is built inside from T; hs is read from the input; softmax runs over
    the KEY dimension (the last one); inputs are not modified.
    Examples: with T = 1 the output equals v; y[:, 0] always equals v[:, 0].
        q = [[[1,0],[1,1],[0,2]]], k = [[[1,0],[0,1],[1,1]]], v = [[[1,0],[0,1],[2,2]]]
        gives [[[1, 0], [0.5, 0.5], [1.0, 1.337425]]]   (Module 07's hand example)
-----------------------------------------------------------------------------------------
"""

import math

import torch
import torch.nn.functional as F

# Write your code below this line.

def causal_attention_single_head(q, k, v):
  S = (q @ k.transpose(1, 2)) / math.sqrt(q.shape[2])
  mask = ~torch.tril(torch.ones((S.shape[-1], S.shape[-1]), dtype=torch.bool))
  weights = F.softmax(S.masked_fill(mask, float('-inf')), -1)
  return weights @ v
