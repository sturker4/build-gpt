"""Module 08 — GPT-2 layers: LayerNorm, gelu, MLP, Block.

YOU write every function and class in this file, including the ``def``/``class`` lines,
below the marker at the bottom. This docstring is the contract: names, signatures,
attribute names and rules are FROZEN because Module 09 stacks your Block
twelve times and loads OpenAI's GPT-2 weights into it BY NAME. notebook §8 restates the
contract; notebook §4-§7 explain every piece used here.

Notation: B = batch size, T = sequence length, C = n_embd (features per position).
All four pieces work on the LAST dimension and accept any leading shape; in the model the
input is (B, T, C).

-----------------------------------------------------------------------------------------
class LayerNorm(nn.Module)
    __init__(self, ndim: int, bias: bool = True, eps: float = 1e-5)
        self.weight: nn.Parameter of shape (ndim,), initialized to ONES   (the learned scale)
        self.bias:   nn.Parameter of shape (ndim,), initialized to ZEROS  (the learned shift),
                     or None when bias=False (then only `weight` is registered)
        Keep eps for forward (e.g. self.eps = eps).
    forward(self, x: Tensor) -> Tensor
        x: float tensor of shape (..., ndim). Returns the same shape and dtype.
            out = (x - mean(x)) / sqrt(var(x) + eps) * weight + bias   (notebook §4, §8)
        with three rules:
            1. mean and var are taken over the LAST dim only, separately for every
               position (every index of the leading dims);
            2. var is the BIASED variance (divide by ndim, not ndim - 1);
            3. eps goes INSIDE the square root.
        No shift when bias is None. Never normalizes across the batch or across positions;
        no running statistics; no difference between train() and eval().
    Examples (weight ones, bias zeros, eps 1e-5):
        LayerNorm(4)(tensor([1., 2., 3., 4.])) ~= [-1.3416, -0.4472, 0.4472, 1.3416]
        LayerNorm(4)(tensor([5., 5., 5., 5.])) == [0., 0., 0., 0.]   (finite, thanks to eps)
        LayerNorm(768) has 1,536 parameters; LayerNorm(768, bias=False) has 768.

gelu(x: Tensor) -> Tensor
    Elementwise GELU, the TANH APPROXIMATION used by GPT-2:
        gelu(x) = 0.5 * x * (1 + tanh( sqrt(2/pi) * (x + 0.044715 * x**3) ))
    Same shape and dtype as x; x is not modified.
    Examples: gelu(0) = 0;  gelu(1) ~= 0.841192;  gelu(-1) ~= -0.158808;  gelu(-3) ~= -0.003637.

class MLP(nn.Module)
    __init__(self, config)
        config: ANY object with attributes n_embd, n_head, block_size, dropout, bias
                (tests pass types.SimpleNamespace(n_embd=32, n_head=4, block_size=8,
                dropout=0.0, bias=True); Module 09's GPTConfig has the same fields).
        Attributes, with exactly these names (Module 09 loads weights by name):
            self.c_fc    = nn.Linear(C, 4 * C, bias=config.bias)    # expand
            self.c_proj  = nn.Linear(4 * C, C, bias=config.bias)    # project back
            self.dropout = nn.Dropout(config.dropout)
        No other parameters.
    forward(self, x: Tensor) -> Tensor
        (..., C) -> (..., C): c_fc, then YOUR gelu, then c_proj, then dropout.
        Each position is processed independently of every other position.
    Example: parameter count for C = 768 is 768*3072 + 3072 + 3072*768 + 768 = 4,722,432.

class Block(nn.Module)
    __init__(self, config)
        Same config object as MLP. Attributes, with exactly these names:
            self.ln_1 = LayerNorm(C, bias=config.bias)     # YOUR LayerNorm class above
            self.attn = CausalSelfAttention(config)        # YOUR Module 07 class (imported below)
            self.ln_2 = LayerNorm(C, bias=config.bias)
            self.mlp  = MLP(config)
        named_parameters() keys are then exactly:
            ln_1.weight, ln_1.bias, attn.c_attn.weight, attn.c_attn.bias,
            attn.c_proj.weight, attn.c_proj.bias, ln_2.weight, ln_2.bias,
            mlp.c_fc.weight, mlp.c_fc.bias, mlp.c_proj.weight, mlp.c_proj.bias
        (only the six .weight keys when config.bias is False).
    forward(self, x: Tensor) -> Tensor
        (B, T, C) -> (B, T, C), PRE-LayerNorm residual structure (GPT-2; equations in
        notebook §7 "Pre-LN" and §8). Behavior:
            - the input x is the residual stream; attention runs first, then the MLP;
            - each sublayer's input is the stream passed through its LayerNorm (attn gets
              ln_1's output, mlp gets ln_2's), and its output is ADDED to the stream;
            - ln_2 sees the stream AFTER the attention output has been added;
            - the stream itself is never normalized in place (no LayerNorm on the
              residual path); the block returns the stream after both additions.
    Examples: output shape == input shape. If both c_proj layers (attn.c_proj and
        mlp.c_proj) have all-zero weight and bias, Block(x) equals x exactly.
        Parameter count for C = 768, n_head = 12: 7,087,872.

Allowed: torch tensor operations (mean, pow, sqrt, tanh, arithmetic, ...), math,
nn.Module, nn.Parameter, nn.Linear, nn.Dropout, your CausalSelfAttention.
Forbidden (a test scans the CODE of this file, comments and strings excluded, and the
tests also block the library functions at run time): PyTorch's ready-made layer norm
(nn.LayerNorm, F.layer_norm / torch.layer_norm), ready-made GELU (F.gelu, nn.GELU) and
ready-made transformer layers (nn.TransformerEncoderLayer, nn.TransformerDecoderLayer).
They are the tests' oracles.
-----------------------------------------------------------------------------------------
"""

import math

import torch
import torch.nn as nn

# PROVIDED — do not edit. Your Module 07 class; a clear message if it is missing.
try:
    from mygpt.model.attention import CausalSelfAttention
except ImportError as _err:
    raise NotImplementedError(
        "M08: Module 07 is a prerequisite. mygpt/model/layers.py imports CausalSelfAttention from "
        "mygpt/model/attention.py, which is missing or does not define it yet. Finish Module 07 first "
        f"(uv run pytest modules/07_causal_attention -q). Original error: {_err}"
    ) from None

# Write your code below this line.


class LayerNorm(nn.Module):
  def __init__(self, ndim: int, bias: bool = True, eps: float = 1e-5):
    super().__init__()
    self.weight = nn.Parameter(torch.ones(ndim))
    self.bias = nn.Parameter(torch.zeros(ndim)) if bias else None
    self.eps = eps
    self.dim = ndim
    self.isbias = bias

  def forward(self, x):
    mean = x.mean(-1, keepdim=True)
    var = x.var(-1, correction=0, keepdim=True)
    y = (x-mean) / torch.sqrt(var + self.eps)
    return (y * self.weight + self.bias) if self.isbias else y * self.weight

def gelu(x):
  gelu = 0.5 * x * (1 + torch.tanh( math.sqrt(2/math.pi) * (x + 0.044715 * x**3) ))
  return gelu

class MLP(nn.Module):
  def __init__(self, config):
    super().__init__()
    self.c_fc = nn.Linear(config.n_embd, 4*config.n_embd, bias=config.bias)
    self.c_proj= nn.Linear(config.n_embd*4, config.n_embd, bias=config.bias)
    self.dropout = nn.Dropout(config.dropout)

  def forward(self, x):
    lin = self.c_fc(x)
    nonlin = gelu(lin)
    proj = self.c_proj(nonlin)
    dropped = self.dropout(proj)

    return dropped


class Block(nn.Module):  
  def __init__(self, config):
   super().__init__()
   self.ln_1 = LayerNorm(config.n_embd, bias=config.bias)
   self.attn = CausalSelfAttention(config)
   self.ln_2 = LayerNorm(config.n_embd, bias=config.bias)
   self.mlp  = MLP(config)

  def forward(self, x):
    res1 = self.attn(self.ln_1(x))
    x2 = x + res1
    res2 =  self.mlp(self.ln_2(x2))
    return x2 + res2
