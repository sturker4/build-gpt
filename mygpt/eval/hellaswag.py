"""Module 16, Tasks 3-7 — HellaSwag: render, mask, score, evaluate.

You write every function, including the ``def`` lines, below the marker at the bottom.
This docstring is the CONTRACT; the signatures are FROZEN. notebook §6-§10
explain every rule; the Specification table in notebook §11 restates them. Shapes: N = 4
candidate rows (one per ending), T = Tmax = the longest row, V = vocabulary size.

-----------------------------------------------------------------------------------------
Tasks 3 and 4
render_example(example: dict, tokenizer) -> tuple[Tensor, Tensor, int]
    example: one HellaSwag item, a dict with at least
             "ctx" (str, the context), "endings" (list of 4 str), "label" (int 0-3
             or its string form, e.g. "2"; always return an int).
    tokenizer: your Module 06 GPT2Tokenizer, or anything with
               ``encode_ordinary(text) -> list[int]``.
    Row i = the context's tokens followed by ending i's tokens. Tokenization rule (the
    tests record the calls): the context is encoded once and each ending separately,
    with ``encode_ordinary``; an ending is encoded with one leading space (" " + ending).
    Returns (tokens, mask, label):
        tokens: (4, Tmax) int64; row i holds row i's tokens from position 0, then zeros
                (padding) up to Tmax = the length of the longest row.
        mask:   (4, Tmax) int64; 1 exactly at the positions of ending i's tokens in row
                i, 0 at every context position and every padding position. (Task 3:
                an all-zero mask of the same shape and dtype for now; Task 4 fills it in.)
        label:  the int example["label"].
    Example (a toy tokenizer, one id per character: "a" -> 1, "b" -> 2, " " -> 3):
        ctx "ab", endings ["a", "bb", "b", "ab"] gives Tmax = 5 and
        tokens [[1,2,3,1,0], [1,2,3,2,2], [1,2,3,2,0], [1,2,3,1,2]]
        mask   [[0,0,1,1,0], [0,0,1,1,1], [0,0,1,1,0], [0,0,1,1,1]]

Task 5
score_completions(logits: Tensor, tokens: Tensor, mask: Tensor) -> tuple[Tensor, Tensor]
    logits: (N, T, V) floats, the model's output on ``tokens``: position t's logits
            score the token that comes AFTER position t.
    tokens, mask: (N, T) int64, as returned by render_example.
    Returns (sum_loss, avg_loss), each (N,) float32:
        sum_loss[i] = the total cross-entropy (nats) of row i's ENDING tokens only, each
                      ending token scored by the logits that predict it
                    = -log P(ending i | context) under the model
                      (context and padding tokens contribute nothing);
        avg_loss[i] = sum_loss[i] / (number of ending tokens of row i).
    Lower is more likely. The losses are computed in float32 even when the logits are
    bf16/fp16. Allowed: F.cross_entropy.
    Example: if every kept position has loss ln 2, a 3-token ending has
    sum_loss 3 ln 2 ~= 2.079 and avg_loss ln 2 ~= 0.693.

Tasks 6 and 7
evaluate_hellaswag(model, tokenizer, device: str, limit: int | None = None,
                   data_path=None) -> dict
    model: a GPT, or anything where ``model(tokens)`` returns ``(logits, loss)`` with
           logits (4, T, V); plus ``.training`` / ``.eval()`` / ``.train(mode)``.
    data_path: a JSON-lines file, one example per line. None -> the full validation set
           via ``assets.get_hellaswag_val()`` (call it through the ``assets`` module
           imported below, at call time, so tests can substitute it).
    limit: None -> every example; an int >= 1 -> only the first ``limit`` examples
           (raise ValueError for limit < 1).
    Rules the tests check: examples are taken in file order; exactly one forward pass
    per example, on its rendered tokens (on ``device``); the prediction for ``acc`` is
    the row with the smallest sum_loss, for ``acc_norm`` the row with the smallest
    avg_loss. It runs in evaluation mode with no graph recorded, and the model's previous
    mode is restored afterwards (also if something raised).
    Returns {"acc": float, "acc_norm": float, "n": int}: the fractions of the n
    evaluated examples whose prediction equals the label.
    Example: OpenAI's GPT-2 (124M) on the first 100 validation examples gives
    {"acc": 0.37, "acc_norm": 0.32, "n": 100}; on all 10,042, acc_norm ~= 0.2955.
-----------------------------------------------------------------------------------------
"""

import json
from pathlib import Path

import torch
import torch.nn.functional as F

from mygpt_support import assets

# Write your code below this line.
