"""Module 03 — MLP character language model with a hand-written backward pass.

YOU write every class and function in this file, including the ``class``/``def`` lines,
below the marker at the bottom. This docstring is the contract: names, signatures,
shapes, dtypes and rules are FROZEN and the tests check exactly these.
notebook §10 restates them with the math; notebook §4–§9 explain every term used here.

Notation: V = vocabulary size (27), T = block_size (context length, 3), E = n_embd
(embedding size, 10), H = n_hidden (hidden units, 200), N = number of examples.

-----------------------------------------------------------------------------------------
build_dataset(words: list[str], stoi: dict[str, int], block_size: int) -> tuple[Tensor, Tensor]
    Every (context, next character) pair of every word, in word order, as
    X: (M, block_size) int64 and Y: (M,) int64, where M = sum over words of len(w) + 1.
    makemore's dataset (notebook §4): one row per character of w + "." (the final "." is
    a target too); its context is the block_size ids just before that character, with
    id 0 (".") standing in for positions before the word starts.
    Example (block_size 3, stoi from names.txt, so e=5, m=13, a=1):
        build_dataset(["emma"], stoi, 3) ->
        X = [[0, 0, 0], [0, 0, 5], [0, 5, 13], [5, 13, 13], [13, 13, 1]]
        Y = [5, 13, 13, 1, 0]

split_words(words: list[str], seed: int = 42) -> tuple[list[str], list[str], list[str]]
    makemore's train / dev / test split, by name, which the tests reproduce exactly:
    the names in one shuffle by Python's ``random`` module seeded with ``seed`` (the
    module-level ``random.seed`` + ``random.shuffle`` and a ``random.Random(seed)``
    give the same order), then the first 80% train, the next 10% dev, the rest test,
    each boundary rounded down. Must not modify ``words``.
    Example: 10 words -> 8 / 1 / 1 names. names.txt (32,033 names) -> 25,626 / 3,203 /
    3,204 names, which build_dataset turns into 182,625 / 22,655 / 22,866 rows.

MLPConfig  (a @dataclass with exactly these fields, in this order)
    vocab_size: int
    block_size: int = 3
    n_embd: int = 10
    n_hidden: int = 200
    Example: MLPConfig(27) -> MLPConfig(vocab_size=27, block_size=3, n_embd=10, n_hidden=200)

init_params(cfg: MLPConfig, generator: torch.Generator) -> dict[str, Tensor]
    Returns {"C", "W1", "b1", "W2", "b2"} (exactly these keys), all float32.
    Shapes: C (V, E), W1 (T*E, H), b1 (H,), W2 (H, V), b2 (V,).
    The tests reproduce the numbers exactly, so:
        - C, W1, b1, W2 are standard-normal draws from ``generator``, in THAT order,
          each drawn in one go at its full shape; b2 is all zeros and uses no draw;
        - scales: C as drawn; W1 times the Kaiming factor for tanh (gain 5/3 over the
          square root of W1's fan-in, T*E; notebook §6 "Why the initialization scale
          matters"); b1 and W2 times 0.01.
    With the defaults and V = 27 that is 11,897 numbers in total.

forward(params: dict[str, Tensor], X: Tensor, Y: Tensor) -> tuple[Tensor, dict[str, Tensor]]
    X: (N, T) int64 context ids; Y: (N,) int64 target ids. The model, for every example
    (notebook §4 explains each ingredient; turning the steps into tensor code is the task):
        1. emb:     each of the example's T ids replaced by its embedding (its row of C)
        2. embcat:  the example's T embeddings laid end to end as one vector
        3. hpreact: that vector times W1, plus b1
        4. h:       tanh of hpreact
        5. logits:  h times W2, plus b2 (one score per character)
        6. probs:   softmax of each example's logits
        7. loss:    the mean over the N examples of -log(the probability given to Y[n])
    Requirements: compute in params' dtype; probs and loss stay finite even when the
    logits are around 1000. The loss is a 0-D tensor.
    Returns (loss, cache). ``cache`` has EXACTLY the keys
        "X", "emb", "embcat", "hpreact", "h", "logits", "probs"
    holding the input ids and the results of steps 1-6, whole batch at once. Work out
    each one's shape from the steps (notebook §7, Predict Q2); a failing test names the
    expected shape. ("X" is in the cache because backward needs to know which rows of C
    were used.) Must not modify params. Works for float32 and float64 params.

backward(params: dict[str, Tensor], cache: dict[str, Tensor], Y: Tensor) -> dict[str, Tensor]
    Inputs: params as given to forward; cache as returned by forward for the same batch;
    Y: (N,) int64 target ids.
    Returns the EXACT gradient of forward's loss with respect to every parameter, as a
    dict with keys "C", "W1", "b1", "W2", "b2", each with the same shape and dtype as the
    parameter. No automatic differentiation. Must not modify params.
    Extra entries are allowed; their keys must start with "d". Some keys of the form
    "d" + (a cache key) are checked by the tests as the gradient of the loss with respect
    to that cache entry, so use that form only with that meaning.

train(params, X, Y, steps: int, batch_size: int, lr_schedule, generator) -> list[float]
    Minibatch SGD with your forward/backward, steps numbered 0 .. steps - 1.
    Rules the tests check:
        - each step trains on a fresh minibatch of ``batch_size`` rows of (X, Y), drawn
          uniformly with replacement. The batch stream must match makemore's: exactly
          ONE ``torch.randint`` draw of the ``batch_size`` row indices per step, from
          ``generator``, and no other use of ``generator`` (notebook §10);
        - ``lr_schedule`` is a callable that maps a step number to that step's learning
          rate; it is called once per step, with 0, 1, ..., steps - 1;
        - each step applies one plain SGD update to every parameter, IN PLACE in the
          tensors of ``params``, so the caller's dict holds the trained values afterwards;
        - the value recorded for a step is its minibatch loss BEFORE the update, as a
          Python float.
    Returns the list of the ``steps`` recorded losses.
    Example: train(params, Xtr, Ytr, 5000, 32, my_schedule, g), where my_schedule is a
    callable YOU write that gives 0.1 for steps 0..3999 and 0.01 from step 4000 on
    (notebook §9 "Learning-rate decay").

Allowed: torch tensor indexing and arithmetic (randn, zeros, zeros_like, arange, exp,
log, tanh, sum, max, mean, @, .T, view, reshape, index_add_, ...), and your own Module 00
one_hot / softmax (import line below). Forbidden in this file (a test scans its text,
comments included): PyTorch's automatic differentiation in any form, anything from
``torch``'s neural-network package or its helper submodule, PyTorch's ready-made softmax /
log-softmax / cross-entropy / NLL, and importing the course's gradient-check helpers.
-----------------------------------------------------------------------------------------
"""

from dataclasses import dataclass
import torch
import random, math
from torch import Tensor
# Optional: reuse your Module 00 work. Uncomment if you want it.
from mygpt.foundations.tensors import one_hot, softmax

# Write your code below this line.
def build_dataset(words: list[str], stoi: dict[str, int], block_size: int):
  xs = [] 
  ys = []
  for word in words:
    pword = "." * block_size + word + "."
    ids = [stoi[ch] for ch in pword]
    for i, let in enumerate(ids):
      c_w = ids[i:i+block_size]
      xs.append(c_w)
      ys.append(ids[i+block_size])
      if ids[i+block_size] == 0:
        break
    
  return torch.tensor(xs, dtype=torch.int64), torch.tensor(ys, dtype=torch.int64)

def split_words(words: list[str], seed: int = 42):
  shuffled = list(words)
  random.Random(seed).shuffle(shuffled)
  first = int(.8 * len(shuffled))
  second = int(.9 * len(shuffled))

  return shuffled[:first], shuffled[first:second], shuffled[second:]


@dataclass
class MLPConfig:
  vocab_size: int
  block_size: int = 3
  n_embd: int = 10
  n_hidden: int = 200

def init_params(cfg: MLPConfig, generator: torch.Generator):
  C  = torch.randn((cfg.vocab_size,cfg.n_embd), generator=generator)
  W1 = torch.randn((cfg.block_size * cfg.n_embd, cfg.n_hidden), generator=generator) * (5/3) / math.sqrt(cfg.block_size * cfg.n_embd)
  b1 = torch.randn(cfg.n_hidden, generator=generator) * 0.01
  W2 = torch.randn((cfg.n_hidden, cfg.vocab_size), generator=generator) * 0.01
  b2 = torch.zeros(cfg.vocab_size)
  return {"C": C, "W1": W1, "b1":b1, "W2":W2, "b2":b2}

def forward(params: dict[str, Tensor], X: Tensor, Y: Tensor):
  cache = {"X": X}
  cache["emb"] = params["C"][X]
  cache["embcat"] = cache["emb"].view(X.shape[0], X.shape[1]*params["C"].shape[1])
  cache["hpreact"] =cache["embcat"] @ params["W1"] + params["b1"]
  cache["h"] = torch.tanh(cache["hpreact"])
  cache["logits"] = cache["h"] @ params["W2"] + params["b2"]
  cache["probs"] = softmax(cache["logits"], dim=-1)
  loss =-torch.log(cache["probs"][torch.arange(len(Y)), Y]).sum() / X.shape[0]

  return loss, cache

def backward(params: dict[str, Tensor], cache: dict[str, Tensor], Y: Tensor):
  dparams = {}
  dlogits = (cache["probs"] - one_hot(Y, cache["probs"].shape[1])) / cache["probs"].shape[0]
  dparams["b2"] = dlogits.sum(0)
  dh = dlogits @ params["W2"].T
  dparams["W2"] = cache["h"].T @ dlogits
  dhpreact = dh * (1 - cache["h"] ** 2)
  dparams["b1"] = dhpreact.sum(0)
  dembcat = dhpreact @ params["W1"].T
  dparams["W1"] = cache["embcat"].T @ dhpreact
  demb = dembcat.view(cache["X"].shape[0]*cache["X"].shape[1], params["C"].shape[1])
  dparams["C"] = torch.zeros_like(params["C"]).index_add_(0, cache["X"].view(-1), demb)

  return dparams

def train(params, X, Y, steps: int, batch_size: int, lr_schedule, generator):
  losses = []
  for step in range(steps):
    idx = torch.randint(0, X.shape[0], (batch_size,), generator=generator)
    xs = X[idx]
    ys = Y[idx]

    loss, cache = forward(params, xs, ys)
    losses.append(loss.item())
    dparams = backward(params, cache, ys)
    lr = lr_schedule(step)
    for key in params:
      params[key] -= lr * dparams[key]
  return losses
