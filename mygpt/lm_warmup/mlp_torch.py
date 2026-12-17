"""Module 04 — the Module 03 MLP language model again, as nn.Modules trained by autograd.

YOU write every class and function in this file, including the ``class``/``def`` lines,
below the marker at the bottom. This docstring is the contract: names, signatures,
shapes and rules are FROZEN and the tests check exactly these. notebook §12
restates them; notebook §4-§11 explain every PyTorch piece used here.

Notation as in Module 03: V = vocab_size (27), T = block_size (3), E = n_embd (10),
H = n_hidden (200), N = number of examples. ``cfg`` is YOUR Module 03 ``MLPConfig``.

Weight layout: in this course a linear layer stores its weight as (fan_in, fan_out) and
computes ``x @ weight + bias``, exactly like Module 03's W1. PyTorch's built-in linear
layer stores the TRANSPOSE, (fan_out, fan_in), and computes ``x @ weight.T + bias``.
notebook §4 "Weight layout" shows both; keep yours in the Module 03 layout.

-----------------------------------------------------------------------------------------
class Linear(nn.Module)
    __init__(self, fan_in: int, fan_out: int, bias: bool = True)
        self.weight: nn.Parameter of shape (fan_in, fan_out), float32, initialized as
                     torch.randn(fan_in, fan_out) / sqrt(fan_in)   (global RNG)
        self.bias:   nn.Parameter of shape (fan_out,), zeros   -- or None if bias=False
    forward(self, x) -> Tensor
        x: (..., fan_in) float  ->  x @ weight + bias  of shape (..., fan_out)
        (no bias term when bias is None). Works for (N, fan_in) and (B, T, fan_in).
    Example: Linear(30, 200).weight.shape == (30, 200); Linear(3, 2, False).bias is None (the tests pass the switch positionally);
        len(list(Linear(30, 200).parameters())) == 2.

class Embedding(nn.Module)
    __init__(self, num_embeddings: int, embedding_dim: int)
        self.weight: nn.Parameter of shape (num_embeddings, embedding_dim), float32,
                     initialized as torch.randn(num_embeddings, embedding_dim)
    forward(self, idx) -> Tensor
        idx: int64 of any shape  ->  the rows of weight picked by idx, shape idx.shape + (embedding_dim,)
    Example: Embedding(27, 10)(torch.zeros(4, 3, dtype=torch.long)).shape == (4, 3, 10).

class Tanh(nn.Module)
    No parameters. forward(self, x) -> torch.tanh(x), same shape.

class MLPLM(nn.Module)
    __init__(self, cfg)        cfg: your Module 03 MLPConfig
        Builds, as attributes with exactly these names:
            self.emb = Embedding(V, E)
            self.fc1 = Linear(T * E, H)
            self.act = Tanh()
            self.fc2 = Linear(H, V)
        and nothing else that holds parameters, so the parameter names are exactly
        emb.weight, fc1.weight, fc1.bias, fc2.weight, fc2.bias (11,897 numbers for MLPConfig(27)).
        Initialization: the SAME distributions as Module 03's init_params. Your Linear
        default gives randn / sqrt(fan_in), so after building the four layers, change the
        values (in place, without autograd recording it) so that, in distribution:
            emb.weight ~ randn                      (unchanged: Embedding's default)
            fc1.weight ~ randn * (5/3) / sqrt(T*E)  (Linear default times 5/3)
            fc1.bias   ~ randn * 0.01               (not zero: redraw it)
            fc2.weight ~ randn * 0.01               (redraw, or rescale the default)
            fc2.bias   = 0                          (unchanged: Linear's default)
        The tests check these spreads statistically, not exact numbers, so the order of
        random draws is your choice. __init__ may construct the parameters however it
        likes, as long as the final parameters are registered nn.Parameters with the
        shapes and init statistics above (keeping the same objects is required only in
        copy_params_from_manual).
    forward(self, X, Y=None) -> tuple[Tensor, Tensor | None]
        X: (N, T) int64; Y: (N,) int64 or None.
        The Module 03 forward pass through the four layers:
            emb (N, T, E) -> joined to (N, T*E) -> fc1 -> act -> fc2 -> logits (N, V)
        loss = F.cross_entropy(logits, Y) (mean over N) if Y is given, else None.
        Returns (logits, loss). No softmax/probs output is needed.
    Example: logits, loss = model(X, Y); logits.shape == (N, 27); loss is a 0-D tensor;
        model(X)[1] is None.

copy_params_from_manual(model: MLPLM, params: dict[str, Tensor]) -> None
    Copies Module 03's parameter dict (keys C, W1, b1, W2, b2, the shapes init_params
    returns) INTO the model's existing parameters:
        C -> emb.weight,  W1 -> fc1.weight,  b1 -> fc1.bias,  W2 -> fc2.weight,  b2 -> fc2.bias
    The shapes already match (that is why Linear uses the Module 03 layout). Rules: copy
    the VALUES in place without autograd recording it; keep every nn.Parameter object (an
    optimizer created earlier must still see the same tensors); keep the model's dtype
    (float32 values copied into a float64 model become float64); afterwards the model

    must not share memory with ``params`` (changing params later must not change the
    Gmodel). Returns None.

train_step(model: MLPLM, X: Tensor, Y: Tensor, optimizer) -> float
    One training step on the minibatch (X, Y): put the model in training mode, clear old
    gradients through the optimizer, forward with Y, backpropagate the loss, let the
    optimizer update the parameters. Returns the loss BEFORE the update as a Python float.
    Works with any torch.optim optimizer (the tests use SGD and AdamW).

evaluate(model: MLPLM, X: Tensor, Y: Tensor) -> float
    The mean cross-entropy of the model on (X, Y) as a Python float. Puts the model in
    evaluation mode (and leaves it there; train_step switches back) and runs the forward
    pass with gradient tracking OFF, so no graph is built and no .grad is touched.

Allowed: torch tensor operations, nn.Module, nn.Parameter, torch.no_grad, F.cross_entropy,
autograd (``loss.backward()``), torch.optim. Forbidden in this file (a test parses the code;
from torch.nn import only Module, Parameter and functional as F): PyTorch's ready-made linear / embedding / tanh layers and their
functional forms, and the ready-made sequential container (they are the referees in the
tests; from Module 07 on you may use the layers). From your Module 03 file you may import only MLPConfig.
-----------------------------------------------------------------------------------------
"""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

# Optional, for type hints only (your Module 03 dataclass). Uncomment if you want it.
# from mygpt.lm_warmup.mlp_manual import MLPConfig

# Write your code below this line.

class Linear(nn.Module):
    def __init__(self, fan_in: int, fan_out: int, bias: bool = True):
        super().__init__()
        self.weight = nn.Parameter(torch.randn(fan_in, fan_out) / math.sqrt(fan_in))
        self.bias = nn.Parameter(torch.zeros(fan_out)) if bias else None
    def forward(self, x):
        return (x @ self.weight + self.bias) if self.bias is not None else x @ self.weight

class Embedding(nn.Module):
    def __init__(self, num_embeddings: int, embedding_dim: int):
        super().__init__()
        self.weight = nn.Parameter(torch.randn(num_embeddings, embedding_dim))
    def forward(self, idx):    
        return self.weight[idx]

class Tanh(nn.Module):
  def forward(self, x):
    return torch.tanh(x)

class MLPLM(nn.Module):
  def __init__(self, cfg):
    super().__init__()
    self.emb = Embedding(cfg.vocab_size, cfg.n_embd)
    self.fc1 = Linear(cfg.block_size * cfg.n_embd, cfg.n_hidden)
    self.act = Tanh()
    self.fc2 = Linear(cfg.n_hidden, cfg.vocab_size)

    with torch.no_grad():
     self.fc1.weight *= 5/3 
     self.fc1.bias += torch.randn(cfg.n_hidden) * 0.01
     self.fc2.weight.copy_(torch.randn(cfg.n_hidden, cfg.vocab_size) * 0.01)

  def forward(self, X, Y=None):
    embcat = self.emb(X).view(X.shape[0], -1)
    hpreact = self.fc1(embcat)
    h = self.act(hpreact)
    logits = self.fc2(h)
    loss = F.cross_entropy(logits, Y) if Y is not None else None
    return logits, loss

def copy_params_from_manual(model: MLPLM, params):
    with torch.no_grad():
      model.emb.weight.copy_(params["C"])
      model.fc1.weight.copy_(params["W1"])
      model.fc1.bias.copy_(params["b1"])
      model.fc2.weight.copy_(params["W2"])
      model.fc2.bias.copy_(params["b2"])
    return

def train_step(model: MLPLM, X, Y, optimizer):
  model.train()
  optimizer.zero_grad()
  _, loss = model(X, Y)
  loss.backward()
  optimizer.step()
  return loss.item()

def evaluate(model, X, Y):
  model.eval()
  with torch.no_grad():
    _, loss = model(X, Y)
  
  return loss.item()
