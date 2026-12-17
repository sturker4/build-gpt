"""Module 07 — causal self-attention, single head and multi-head.

YOU write every function and class in this file, including the ``def``/``class`` lines,
below the marker at the bottom. This docstring is the contract: names, signatures,
shapes and rules are FROZEN because Module 08 puts CausalSelfAttention
inside a Block and Module 09 loads GPT-2's weights into it by attribute name. notebook §7
restates the contract; notebook §4-§6 explain every piece used here.

Notation: B = batch size, T = sequence length (positions), C = n_embd (features per
token), nh = n_head, hs = C // nh (head size). Attention matrices are (T, T) with
row = QUERY position, column = KEY position.

-----------------------------------------------------------------------------------------
causal_attention_single_head(q: Tensor, k: Tensor, v: Tensor) -> Tensor
    q, k, v: float tensors of shape (B, T, hs) each (same shape, same dtype).
    Returns y of shape (B, T, hs), same dtype, where for every batch element b and
    query position t:
        scores[t, s] = (q[b, t] . k[b, s]) / sqrt(hs)          for every key position s
        weights[t, :] = softmax over s of scores[t, :], with every s > t excluded
                        (it receives exactly zero weight)
        y[b, t] = sum over s of weights[t, s] * v[b, s]
    Rules: hs is read from the input's last dimension; the causal mask is built inside
    the function from T (no block_size here); softmax runs over the KEY dimension so each
    row of weights sums to 1; inputs are not modified. Must NOT call the library's fused
    attention function (a test checks this): this is the version you write by hand.
    Examples: with T = 1 the output equals v. For any T, y[:, 0] equals v[:, 0]
    (position 0 can only look at itself).

class CausalSelfAttention(nn.Module)
    What it is: ONE multi-head attention layer of GPT-2. It takes every token's vector
    (B, T, C) and returns an updated vector per token (B, T, C), each built from
    information in that token and the tokens before it. Module 08 puts it inside a Block;
    Module 09 stacks 12 Blocks into GPT-2 and loads OpenAI's trained weights into it by
    attribute name, which is why the names below are fixed.
    __init__(self, config, use_flash: bool = False)
        config: ANY object with attributes n_embd, n_head, block_size, dropout, bias
                (tests pass types.SimpleNamespace(n_embd=32, n_head=4, block_size=8,
                dropout=0.0, bias=True); Module 09's GPTConfig has the same fields).
        Checks n_embd % n_head == 0 with ``assert``.
        Attributes, with exactly these names (Module 09 loads weights by name):
            c_attn         nn.Linear. The learned layer that gives every token its q, k
                           and v, for all heads at once, side by side.
            c_proj         nn.Linear. The learned layer applied after the heads are
                           merged; it mixes the heads' outputs into the layer's output.
            attn_dropout   dropout on the attention weights (rate config.dropout).
            resid_dropout  dropout on c_proj's output (rate config.dropout).
            n_head, n_embd the config values, kept for forward.
            use_flash      read at EVERY forward call, so it can be flipped later.
            mask           a buffer holding the causal mask for the longest allowed
                           sequence (block_size); not a parameter, not in state_dict.
        c_attn and c_proj are the only layers with learned weights. Their biases exist
        only when config.bias is True.
        No other parameters: state_dict keys are exactly c_attn.weight, c_attn.bias,
        c_proj.weight, c_proj.bias (only the two weights when bias=False).
        Parameter count for C = 768: 768*2304 + 2304 + 768*768 + 768 = 2,362,368.
    forward(self, x: Tensor) -> Tensor
        x: (B, T, C) float with 1 <= T <= block_size.  Returns (B, T, C).
        The output of c_attn is split along its last dimension into q, k, v in THAT
        order (GPT-2's layout), each (B, T, C); each is split into nh heads of size hs;
        every head does causal scaled dot-product attention exactly as in the
        single-head function (manual path: the mask comes from self.mask, cut to T x T;
        self.attn_dropout is applied to the attention weights after softmax); the heads'
        outputs are put back side by side into (B, T, C) (head 0's hs features first);
        then c_proj, then self.resid_dropout.
        Flash path (use_flash True): the mask/scale/softmax/weights-times-values part is
        done by one call to torch.nn.functional.scaled_dot_product_attention with
        is_causal=True and dropout_p = self.attn_dropout.p while training, 0.0 in eval
        mode. Everything else (projections, head split and merge, resid_dropout) is the
        same code as the manual path. Both paths must agree to 1e-5.
    Example: CausalSelfAttention(cfg)(torch.randn(2, 5, 32)).shape == (2, 5, 32) for the
        config above; list(m.state_dict()) has 4 keys; m.mask.shape == (8, 8).

Allowed: torch tensor operations, torch.tril, masked_fill, F.softmax, matmul (@),
view / transpose / contiguous / split, nn.Linear, nn.Dropout, register_buffer, math.
Forbidden (a test scans the CODE of this file, comments and strings excluded):
PyTorch's ready-made attention modules (nn.MultiheadAttention, nn.TransformerEncoderLayer,
nn.TransformerDecoderLayer, nn.Transformer), and more than ONE call site of
scaled_dot_product_attention (it belongs only in the flash branch).
-----------------------------------------------------------------------------------------
"""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

# Write your code below this line.

def causal_attention_single_head(q, k, v):
  S = (q @ k.transpose(-2, -1)) / math.sqrt(q.shape[-1])
  mask = ~torch.tril(torch.ones((S.shape[-1], S.shape[-1]), dtype=torch.bool))
  weights = F.softmax(S.masked_fill(mask, float('-inf')), -1)
  return weights @ v

class CausalSelfAttention(nn.Module):
  def __init__(self, config, use_flash: bool = False):
    super().__init__()
    self.use_flash = use_flash
    self.c_attn = nn.Linear(config.n_embd, 3 * config.n_embd, config.bias)
    self.c_proj = nn.Linear(config.n_embd, config.n_embd, config.bias)
    self.attn_dropout = nn.Dropout(config.dropout)
    self.resid_dropout = nn.Dropout(config.dropout)
    self.n_head = config.n_head
    self.n_embd = config.n_embd
    self.register_buffer("mask", torch.tril(torch.ones((config.block_size, config.block_size), dtype=torch.bool)), persistent=False)

    assert config.n_embd % config.n_head == 0, "n_embd must be divisible by n_head"

  def forward(self, x):
    projections = self.c_attn(x)
    q, k, v = projections.split(self.n_embd, dim=2)
    hs = self.n_embd // self.n_head
    
    qheads = q.view(x.shape[0], x.shape[1], self.n_head, hs).transpose(1,2)
    kheads = k.view(x.shape[0], x.shape[1], self.n_head, hs).transpose(1,2)
    vheads = v.view(x.shape[0], x.shape[1], self.n_head, hs).transpose(1,2)
    
    if self.use_flash:
      if self.training:
        att_out = F.scaled_dot_product_attention(qheads, kheads, vheads, is_causal=True, dropout_p=self.attn_dropout.p)
      else:
        att_out = F.scaled_dot_product_attention(qheads, kheads, vheads, is_causal=True, dropout_p=0.0)
    else:
      S = (qheads @ kheads.transpose(-2, -1)) / math.sqrt(qheads.shape[-1])
      weights = F.softmax(S.masked_fill(~self.mask[:x.shape[1], :x.shape[1]], float('-inf')), -1)
      dropped_w = self.attn_dropout(weights)
      att_out = dropped_w @ vheads
    merged_heads = att_out.transpose(1,2).reshape(x.shape[0], x.shape[1], x.shape[2])
    out_proj = self.c_proj(merged_heads)
    return self.resid_dropout(out_proj)
