"""Module 02 — bigram character language model: counting, then gradient.

YOU write every function in this file, including its ``def`` line, below the marker at
the bottom. This docstring is the contract: names, signatures, shapes, dtypes and rules
are FROZEN and the tests check exactly these. notebook §11 restates them with
the math; notebook §4–§10 explain every term used here.

Notation: ``V`` = vocabulary size (27 for names.txt), ``N`` = number of bigram examples.
A *bigram* is a pair (current character, next character). Every word ``w`` is read as
``"." + w + "."`` so that ``"."`` (index 0) marks both the start and the end: ``"ab"``
contributes the three bigrams (".", "a"), ("a", "b"), ("b", ".").

-----------------------------------------------------------------------------------------
build_vocab(words: list[str]) -> tuple[dict[str, int], dict[int, str]]
    Returns ``(stoi, itos)``. ``stoi["."] == 0``; the distinct characters of all words,
    in sorted order, get ids 1, 2, 3, ...; ``itos`` is the exact inverse of ``stoi``.
    Words never contain ".". Plain dicts (not a class, unlike Module 00's CharVocab).
    Example: build_vocab(["emma", "ava"]) ->
        ({".": 0, "a": 1, "e": 2, "m": 3, "v": 4}, {0: ".", 1: "a", 2: "e", 3: "m", 4: "v"})

count_bigrams(words: list[str], stoi: dict[str, int]) -> Tensor
    Returns ``N`` of shape (V, V), dtype torch.int64, V = len(stoi), where
    ``N[i, j]`` = number of times character ``itos[i]`` is immediately followed by
    ``itos[j]`` over all words read as "." + w + ".". Row = current char, column = next.
    Use the ids from the ``stoi`` you are given (do not assume any particular order).
    Example: count_bigrams(["ab"], {".": 0, "a": 1, "b": 2}) ->
        tensor([[0, 1, 0],
                [0, 0, 1],
                [1, 0, 0]])

bigram_probs(counts: Tensor, smoothing: int = 1) -> Tensor
    Returns ``P`` of shape (V, V), dtype torch.float32, with
    ``P[i, j] = (counts[i, j] + smoothing) / sum_k (counts[i, k] + smoothing)``,
    so every row sums to 1. Must not modify ``counts``.
    Example: counts [[0, 3], [1, 1]], smoothing=1 -> [[0.2, 0.8], [0.5, 0.5]].

nll(words: list[str], P: Tensor, stoi: dict[str, int]) -> float
    Mean negative log-likelihood (natural log) of every bigram of every word, including
    the start bigram (".", first char) and the end bigram (last char, "."):
    ``-(1/M) * sum over all M bigrams (a, b) of log P[stoi[a], stoi[b]]``.
    Returns a Python float. If some bigram has probability 0 the answer is ``inf``
    (``torch.log`` of 0 is -inf, which gives that automatically).
    Example: with P uniform (every entry 1/V) the result is log(V) for any words.

sample_word(P: Tensor, itos: dict[int, str], generator: torch.Generator, max_len: int = 30) -> str
    Generate one word. Start at id 0 ("."). Repeatedly draw the next id from row
    ``P[current]``: exactly one ``torch.multinomial`` draw per character, from
    ``generator`` (a test compares with makemore's seeded samples; notebook §11);
    if the drawn id is 0, stop; otherwise append ``itos[id]`` and continue from that id.
    Also stop once the word has ``max_len`` characters. Return the characters joined,
    WITHOUT any ".". Same generator seed -> same word.
    Example: if row 0 puts all mass on "a", row "a" all mass on "b", row "b" all mass on
    "." -> returns "ab".

bigram_loss_and_grad(W: Tensor, xs: Tensor, ys: Tensor) -> tuple[Tensor, Tensor]
    W: (V, V) floating point (float32 or float64), the table of logits.
    xs, ys: (N,) int64, ``xs[n]`` = id of the current character, ``ys[n]`` = id of the
    character that actually came next.
    Forward:  the bigram neural network of notebook §9 on the batch: the logits for
              example n come from one-hot(xs[n]) times W; ``loss`` is the mean
              negative log-likelihood of ys under the softmax of those logits, a 0-D
              tensor in W's dtype, finite even for large logits. No Python loop over
              the N examples.
    Backward (derived in notebook §9, by hand):
              dW = d(loss)/dW, shape (V, V), W's dtype — the EXACT gradient.
    Returns ``(loss, dW)``. Must not modify ``W``.
    Example: W = [[0, ln 3], [0, 0]], xs = [0], ys = [1]: probs row = [0.25, 0.75],
        loss = -log 0.75 = 0.287682, dW = [[0.25, -0.25], [0, 0]].

Allowed: torch tensor indexing and arithmetic (zeros, arange, exp, log, sum, max, mean,
@, ...), torch.multinomial, and your own Module 00 one_hot / softmax (import line below).
Forbidden in this file (a test scans its text, comments included): PyTorch's automatic
differentiation in any form, and PyTorch's ready-made softmax / cross-entropy / NLL
functions or classes. The gradient is the point of this module: you derive it by hand.
-----------------------------------------------------------------------------------------
"""

import torch
from torch import Tensor

# Optional: reuse your Module 00 work. Uncomment if you want it.
from mygpt.foundations.tensors import one_hot, softmax

# Write your code below this line.

def build_vocab(words: list[str]):
  concat = ""
  for word in words:
    concat += word

  word_set = sorted(set(concat))

  itos = {i+1: let for i, let in enumerate(word_set)}
  itos[0] = "."

  stoi = {let: i+1 for i, let in enumerate(word_set)}
  stoi["."] = 0

  return(stoi,itos)

def get_bigrams(word):
  word = "." + word + "."
  return list(zip(word, word[1:]))

def count_bigrams(words, stoi):
   table = torch.zeros((len(stoi),len(stoi)), dtype=torch.int64)
   
   for word in words:
     bigrams = get_bigrams(word) 
     for bigram in bigrams:
       cur, nex = bigram
       table[stoi[cur], stoi[nex]] += 1
   return table

def bigram_probs(counts, smoothing=1):
  table = (counts+smoothing).clone()
  num_let = table.sum(dim=1, keepdim=True)
  return table/num_let

def nll(words: list[str], P: Tensor, stoi: dict[str, int]):
  log_loss = 0
  bigrams = 0
  for w in words:
    w = "." + w + "."
    logs = torch.tensor([P[stoi[a], stoi[b]].item() for a, b in zip(w, w[1:])])  
    log_loss += logs.log().sum().item()
    bigrams += len(logs)
  loss = -1/bigrams * log_loss 
  
  return loss

def sample_word(P: Tensor, itos: dict[int, str], generator: torch.Generator, max_len: int = 30):
  word = ""
  numlet = 0
  current = torch.multinomial(P[0], num_samples=1, replacement=True, generator=generator).item()

  while current != 0 and numlet < max_len:
    word += itos[current]
    numlet += 1
    current = torch.multinomial(P[current], num_samples=1, replacement=True, generator=generator).item()

  return word

def bigram_loss_and_grad(W: Tensor, xs: Tensor, ys: Tensor):
  xenc = one_hot(xs, W.shape[0]).to(W.dtype)
  yenc = one_hot(ys, W.shape[0]).to(W.dtype)  
  logits = xenc @ W
  probs  = softmax(logits, dim=1)
  
  idx = torch.arange(len(ys))
  correct_prob = probs[idx, ys]
  loss = -correct_prob.log().sum() / len(xs)

  dlogits = (probs - yenc) / len(xs)
  dW = xenc.T @ dlogits

  return loss, dW
