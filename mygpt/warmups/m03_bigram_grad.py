"""Module 03 warm-up rep (from memory): bigram_loss_and_grad.

Write this from memory, without opening your Module 02 file or notebook. Do not import
it from Module 02 either: a test checks that this file never names the Module 02 module
(mygpt dot warmup dot bigram, in any import form), so write the function here.
If you are stuck for more than ~15 minutes, look back, close it, and write it again.

-----------------------------------------------------------------------------------------
bigram_loss_and_grad(W: Tensor, xs: Tensor, ys: Tensor) -> tuple[Tensor, Tensor]
    W: (V, V) float32 or float64, a table of logits (row = current id).
    xs, ys: (N,) int64; xs[n] = current id, ys[n] = the id that actually came next.
    The model is Module 02's bigram neural network on the batch (xs, ys); ``loss`` is its
    mean negative log-likelihood of ys, a 0-D tensor in W's dtype, finite even for large
    logits.
    Returns (loss, dW) where dW = d(loss)/dW exactly, shape (V, V), W's dtype.
    Must not modify W. No Python loop over the N examples.
    Example: W = [[0, ln 3], [0, 0]], xs = [0], ys = [1]: probs row = [0.25, 0.75],
        loss = -log 0.75 = 0.287682, dW = [[0.25, -0.25], [0, 0]].

Forbidden (a test scans this file, comments included): PyTorch's automatic
differentiation in any form and PyTorch's ready-made softmax / cross-entropy / NLL.
-----------------------------------------------------------------------------------------
"""

import torch
from torch import Tensor
from mygpt.foundations.tensors import one_hot, softmax
# Write your code below this line.
def bigram_loss_and_grad(W: Tensor, xs: Tensor, ys: Tensor):
  xenc = one_hot(xs, W.shape[0]).to(W.dtype)
  yenc = one_hot(ys, W.shape[0]).to(W.dtype)
  
  logits = xenc @ W
  probs = softmax(logits, dim=1)
  idx = torch.arange(len(ys))
  real_prob = probs[idx, ys]

  loss = -real_prob.log().sum() / len(ys)

  dlogits = (probs - yenc) / len(xs)
  dW = xenc.T @ dlogits

  return loss, dW

