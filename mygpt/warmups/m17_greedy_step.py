"""Module 17 warm-up rep (from memory): one step of Module 09's greedy decoder.

Write this from memory, without opening your mygpt/generate.py or the Module 09 notebook, and
without importing anything from the mygpt package (a test checks that this file does not).
Aim for 10 minutes.

-----------------------------------------------------------------------------------------
greedy_next_token(model, idx: Tensor) -> Tensor
    model: anything with GPT's interface: model(idx) returns (logits (B, T, V), loss), and
           model.config.block_size is the longest context it accepts.
    idx:   (B, T) int64 token ids; T may be larger than block_size.
    Returns a (B, 1) int64 tensor: for every row, the id with the highest logit at the
    LAST position (ties: the lowest id), computed on the LAST block_size tokens of idx
    only. No gradients are recorded. Do not
    change the model's train/eval mode here; that is generate's job.
    Example: with Module 09's rule model ("next = (first + last + length) % 10" of the
    context) and block_size 4, idx [[3, 1, 4, 1, 5, 9]] is cropped to [4, 1, 5, 9] and the
    result is [[7]] (4 + 9 + 4 = 17).
-----------------------------------------------------------------------------------------
"""

import torch

# Write your code below this line.
