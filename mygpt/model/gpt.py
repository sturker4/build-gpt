"""Module 09 — the full GPT-2 model: config, embeddings, initialization, loss, weight loading.

YOU write every class and method in this file, including the ``class``/``def`` lines,
below the marker at the bottom. This docstring is the contract: names, signatures and
attribute names are FROZEN because Module 11 trains this model, Module 16
evaluates it and Module 17 samples from it, and because OpenAI's weights are loaded into
it BY NAME. notebook §10 restates the contract; notebook §4-§9 explain every piece used here.

Notation: B = batch size, T = sequence length, C = n_embd, V = vocab_size,
L = n_layer. Token ids are int64 ("long").

-----------------------------------------------------------------------------------------
@dataclass
class GPTConfig
    Fields, in this order, with these defaults (the defaults ARE GPT-2 small, 124M):
        block_size: int = 1024     # longest sequence the model accepts (rows of wpe)
        vocab_size: int = 50257    # rows of wte; 50304 is the padded option (notebook §4)
        n_layer: int = 12          # number of Blocks
        n_head: int = 12
        n_embd: int = 768          # C
        dropout: float = 0.0       # we train with 0.0 (notebook §4); the layers still exist
        bias: bool = True          # False removes every bias, including LayerNorm's
    Example: GPTConfig().n_embd == 768; GPTConfig(n_layer=4).n_head == 12.

class GPT(nn.Module)
    __init__(self, config: GPTConfig)
        Keeps the config as self.config and builds, with exactly these names:
            self.transformer = an nn.ModuleDict with exactly five entries:
                wte  : nn.Embedding(V, C)            token embedding table, weight (V, C)
                wpe  : nn.Embedding(block_size, C)   learned position table, weight (block_size, C)
                drop : nn.Dropout(config.dropout)
                h    : nn.ModuleList of L of YOUR Module 08 Blocks, Block(config)
                ln_f : YOUR Module 08 LayerNorm(C, bias=config.bias)   (the final LayerNorm)
            self.lm_head = nn.Linear(C, V, bias=False)
        Weight tying: lm_head.weight must be THE SAME Parameter object as
        transformer.wte.weight (``model.lm_head.weight is model.transformer.wte.weight``).
        It then appears once in parameters()/named_parameters() (as
        transformer.wte.weight) and twice in state_dict() (both names).
        Initialization (GPT-2's rule), applied at the end of __init__:
            - every nn.Linear weight and every nn.Embedding weight ~ Normal(mean 0, std 0.02);
            - every nn.Linear bias = 0;
            - LayerNorm keeps its own init (weight 1, bias 0);
            - then every parameter whose name ends in "c_proj.weight" (attn.c_proj and
              mlp.c_proj in every Block, 2·L tensors) is re-drawn from
              Normal(0, 0.02 / sqrt(2 * L)).
        The first two rules live in a method
            _init_weights(self, module: nn.Module) -> None
        that initializes ONE module according to its type (Linear / Embedding / other:
        untouched); __init__ applies it to every submodule with self.apply(...).
        named_parameters() for GPTConfig() gives exactly 148 names: "transformer." + each
        key of mygpt_support.hf_keys.HF_PARAM_SHAPES (the attention mask is a non-persistent
        buffer, not a parameter).

    forward(self, idx: Tensor, targets: Tensor | None = None) -> tuple[Tensor, Tensor | None]
        idx:     (B, T) int64 token ids, 1 <= T <= block_size. A longer T must fail with an
                 AssertionError (``assert``) whose message names T and block_size.
        targets: (B, T) int64 or None. targets[b, t] is the token that FOLLOWS idx[b, t]
                 (the caller has already shifted them; do not shift here).
        Computes, in order (notebook §4 has the shape walk):
            token embeddings wte(idx) (B, T, C) + position embeddings wpe(positions
            0..T-1) (T, C), broadcast over B; then drop; then every Block in h in order;
            then ln_f; then lm_head.
        Returns (logits, loss):
            logits (B, T, V) float: one score per vocabulary entry at EVERY position;
            loss   = mean cross-entropy over all B*T positions,
                     F.cross_entropy over logits flattened to (B*T, V) and targets
                     flattened to (B*T,), a 0-dim tensor; None when targets is None.
        Example: for GPTConfig(block_size=8, vocab_size=64, n_layer=2, n_head=2, n_embd=32),
            model(torch.zeros(3, 5, dtype=torch.long)) returns logits of shape (3, 5, 64)
            and None; at initialization the loss on any targets is close to ln(64) = 4.16.

    get_num_params(self, non_embedding: bool = True) -> int
        Number of parameter VALUES (sum of numel), each Parameter counted once (so the tied
        lm_head adds nothing). With non_embedding=True, subtract transformer.wpe's
        weight (nanoGPT's convention: wte is kept because it is also the output layer).
        Example: GPT(GPTConfig()).get_num_params(non_embedding=False) == 124_439_808 and
        GPT(GPTConfig()).get_num_params() == 123_653_376.

    @classmethod
    from_pretrained_gpt2(cls, weights_path: str | Path | None = None) -> GPT
        Builds cls(GPTConfig()) (the defaults are GPT-2 small, dropout 0.0) and fills it
        with OpenAI's trained weights read from Hugging Face's `gpt2` model.safetensors:
            - weights_path None -> use mygpt_support.assets.get_gpt2_weights() (cached
              download, 548 MB); read the file with safetensors.torch.load_file(path),
              which returns a dict {name: tensor} (160 entries).
            - file names have no "transformer." prefix: file "h.0.ln_1.weight" goes to the
              model's "transformer.h.0.ln_1.weight" (notebook §7 has the table;
              mygpt_support/hf_keys.py lists every name and stored shape).
            - skip the 12 entries "h.N.attn.bias" (an old saved copy of the causal mask) and
              any "...attn.masked_bias"; they are not parameters.
            - the four Conv1D weights of every block, names ending in attn.c_attn.weight,
              attn.c_proj.weight, mlp.c_fc.weight, mlp.c_proj.weight, are stored
              (fan_in, fan_out) and must be TRANSPOSED to nn.Linear's (fan_out, fan_in).
              Decide by NAME: attn.c_proj is 768 x 768, so its shape cannot tell you.
            - every other tensor is copied as is; lm_head.weight is not in the file (it is
              tied to wte).
            - COPY each value into the model's existing parameter (in-place copy under
              torch.no_grad()); never make a parameter point at the file's tensor. (The
              file's tensors live in a memory buffer whose address is not aligned for
              float32; on Apple laptops some matrix routines can crash the whole process
              with "Bus error" on such memory (seen with Hugging Face's generate on an M1;
              not every routine does). A test checks that you copied.)
            - check as you go: every name you copy into must exist in the model with
              exactly the expected shape, and afterwards every parameter of the model must
              have been filled (raise an AssertionError naming the culprit otherwise).
        Returns the model; tying must still hold after loading.
        Example: GPT.from_pretrained_gpt2().eval() continues "Hello, I'm a language model,"
            greedily with " not a programming language. I'm a language model. ..." (see
            notebook §9 "GPT-2 speaks" and tests/fixtures/m09_hf_gpt2.json).

    configure_optimizers(self, weight_decay: float, learning_rate: float,
                         betas: tuple[float, float], device_type: str) -> torch.optim.AdamW
        Returns torch.optim.AdamW over every parameter with requires_grad=True, in exactly
        two parameter groups:
            group 0: every parameter with 2 or more dimensions (weight matrices and
                     embedding tables), "weight_decay": weight_decay
            group 1: every parameter with fewer than 2 dimensions (biases, LayerNorm
                     weights and biases), "weight_decay": 0.0
        Each parameter appears exactly once (the tied wte/lm_head weight once, in group 0).
        lr=learning_rate, betas=betas, AdamW's default eps. Pass fused=True only when
        device_type == "cuda" and AdamW's signature has a "fused" argument; otherwise
        leave it out (an explicit fused=False is equivalent).
        Example: for GPTConfig(block_size=64, vocab_size=512, n_layer=4, n_head=4,
            n_embd=128), group 0 holds 18 tensors and group 1 holds 34.

Allowed: torch, torch.nn (nn.Module, nn.ModuleDict, nn.ModuleList, nn.Embedding, nn.Linear,
nn.Dropout, nn.init), torch.nn.functional.cross_entropy, torch.optim.AdamW,
safetensors.torch.load_file, math, inspect, dataclasses, your Block and LayerNorm.
Forbidden (a test scans the CODE of this file, comments and strings excluded): the
transformers library (and its GPT2LMHeadModel), nn.TransformerEncoder / nn.Transformer*
modules. Hugging Face's model is the tests' oracle, not a building block.
-----------------------------------------------------------------------------------------

TASK 6 — generate. The contract is here, but the CODE goes in mygpt/generate.py (the
tests and Module 17 import it from there): a plain function, not a method of GPT, written
below that file's marker, including the ``def`` line and the decorator.

@torch.no_grad()
generate(model, idx: Tensor, max_new_tokens: int, temperature: float = 1.0,
         top_k: int | None = None, top_p: float | None = None,
         generator: torch.Generator | None = None, stop_token: int | None = None,
         valid_vocab_size: int | None = None) -> Tensor
    model: a GPT (Module 09) or anything with the same interface: model(idx) returns
           (logits (B, T, V), loss) and model.config.block_size is its longest context.
    idx:   (B, T) int64 prompt token ids, T >= 1 (T may be LARGER than block_size).
    Returns a NEW (B, T + max_new_tokens) int64 tensor: the prompt followed by the
    generated tokens. idx itself is not modified.

    Greedy decoding: always take the highest-scoring token; no softmax, no sampling.
    The output is then deterministic, so the tests can compare it token for token with
    Hugging Face's GPT-2. (Sampling from the softmax probabilities arrives in Module 17.)
    max_new_tokens steps, one new token for every row per step. Rules:
        - the model never receives more than block_size tokens: at each step it sees
          only the LAST block_size tokens of the sequence so far;
        - the new token is the id with the highest logit at the LAST position (ties:
          the lowest id);
        - no gradients are recorded (the decorator); the model runs in eval mode
          (dropout off), and it is returned in the train/eval mode it had when generate
          was called.
    max_new_tokens = 0 returns a copy of idx.

    Module 09 scope: the sampling arguments must keep their defaults. If temperature !=
    1.0, or top_k, top_p, generator or stop_token is not None, raise NotImplementedError
    with a message saying sampling arrives in Module 17.

    Example: with the real GPT-2 (Task 4) and the prompt ids of
    "Hello, I'm a language model," (8 tokens), generate(model, idx, 20) has shape (1, 28)
    and decodes to "Hello, I'm a language model, not a programming language. I'm a
    language model. I'm a language model. I'm a".

    Forbidden in mygpt/generate.py (a test scans its CODE): the transformers library.
-----------------------------------------------------------------------------------------
"""

import inspect
import math
from dataclasses import dataclass
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import load_file

from mygpt_support.assets import get_gpt2_weights

# PROVIDED — do not edit. Your Module 08 classes; a clear message if they are missing.
try:
    from mygpt.model.layers import Block, LayerNorm
except ImportError as _err:
    raise NotImplementedError(
        "M09: Module 08 is a prerequisite. mygpt/model/gpt.py imports Block and LayerNorm from "
        "mygpt/model/layers.py, which does not define them yet. Finish Module 08 first "
        f"(uv run pytest modules/08_gpt2_layers -q). Original error: {_err}"
    ) from None

# Write your code below this line.

@dataclass
class GPTConfig:
  block_size: int = 1024
  vocab_size: int = 50257
  n_layer: int = 12
  n_head: int = 12
  n_embd: int = 768
  dropout: float = 0.0
  bias: bool = True

class GPT(nn.Module):
  def __init__(self, config):
    super().__init__()
    self.config = config
    self.transformer = nn.ModuleDict(dict(
      wte = nn.Embedding(config.vocab_size, config.n_embd),
      wpe = nn.Embedding(config.block_size, config.n_embd),
      drop = nn.Dropout(config.dropout),
      h = nn.ModuleList([Block(config) for _ in range(config.n_layer)]),
      ln_f = LayerNorm(config.n_embd, bias=config.bias)))
    self.lm_head = nn.Linear(config.n_embd, config.vocab_size, bias=False)
    self.lm_head.weight = self.transformer["wte"].weight

    self.apply(self._init_weights)

    for name, p in self.named_parameters():
      if name.endswith("c_proj.weight"):
        with torch.no_grad():
          p.mul_(1 / math.sqrt(2 * self.config.n_layer))
  def get_num_params(self, non_embedding: bool = True):
    total = sum(p.numel() for p in self.transformer.parameters())
    return total if not non_embedding else total - sum(p.numel() for p in self.transformer["wpe"].parameters())

  def forward(self, idx, targets = None):
    assert idx.shape[1] <= self.config.block_size, "input's block size should be equal or less than model block size"
    first = self.transformer["wte"](idx) + self.transformer["wpe"](torch.arange(idx.shape[1]))
    x = self.transformer["drop"](first)
    for block in self.transformer["h"]:
      x = block(x)
    ln_f = self.transformer["ln_f"](x)
    logits = self.lm_head(ln_f)
    if targets is not None:
      loss = F.cross_entropy(logits.view(idx.shape[0] * idx.shape[1], self.config.vocab_size), targets.view(targets.shape[0] * targets.shape[1]))
    else:
      loss = None

    return logits, loss
    
  def _init_weights(self, module):
    if isinstance(module, nn.Linear):
      if module.bias is not None:
        nn.init.normal_(module.weight, mean=0.0, std=0.02) 
        nn.init.zeros_(module.bias)
      else:
        nn.init.normal_(module.weight, mean=0.0, std=0.02)
    elif isinstance(module, nn.Embedding):
      nn.init.normal_(module.weight, mean=0.0, std=0.02)

    return
      

  @classmethod
  def from_pretrained_gpt2(cls, weights_path: str | Path | None = None):
    path = weights_path if weights_path is not None else get_gpt2_weights()
    gpt2_dict = load_file(str(path))

    my_gpt = cls(GPTConfig())
    mygpt_dict = dict(my_gpt.named_parameters())
    
    processed = set()
  
    for name, p in gpt2_dict.items():
      if name.endswith("attn.bias") and "c_" not in name:
        continue
      name_mygpt = "transformer." + name
      assert name_mygpt in mygpt_dict, f"{name_mygpt} not in your model's parameters"

      if "c_" in name_mygpt and name_mygpt.endswith(".weight"):
        gpt2_tensor = p.T
      else:
        gpt2_tensor = p

      assert gpt2_tensor.shape == mygpt_dict[name_mygpt].shape, f"gpt2 and your model's tensor for parameter {name_mygpt}"
      
      with torch.no_grad():
        mygpt_dict[name_mygpt].copy_(gpt2_tensor)
      
      processed.add(name_mygpt)
      
    assert processed == set(mygpt_dict.keys()), f"not all parameters were copied. missing parameters: {set(mygpt_dict.keys()) - processed}"
    
    return my_gpt


  def configure_optimizers(self, weight_decay: float, learning_rate: float, betas: tuple[float, float], device_type: str):
    two_Ds = [] 
    one_Ds = []
    for name, p in self.named_parameters():
      if p.requires_grad:
        if p.dim() == 1:
          one_Ds.append(p)
        elif p.dim() == 2:
          two_Ds.append(p)
    
    fused = (device_type == "cuda")
    opt = torch.optim.AdamW([{"params": two_Ds, "weight_decay": weight_decay},
                             {"params": one_Ds, "weight_decay": 0}], lr=learning_rate, betas=betas, fused=fused)
    return opt

@torch.no_grad()
def generate(model, idx, max_new_tokens, temperature = 1.0, top_k=None, top_p=None, generator=None, stop_token=None, valid_vocab_size=None):
  if temperature != 1.0 or top_k is not None or top_p is not None or generator is not None or stop_token is not None:
    raise NotImplementedError("sampling arguments (temperature, top_k, top_p, generator, stop_token) not accepted yet")

  block_size = model.config.block_size
  if max_new_tokens == 0:
    return idx.clone()

  was_training = model.training
  model.eval()
  for _ in range(max_new_tokens):
    logits, loss = model(idx[:, -block_size:])
    argmax = torch.argmax(logits[:, -1, :], dim=-1, keepdim=True)
    idx = torch.cat((idx, argmax), dim=1)
  if was_training:
    model.train()
  return idx

