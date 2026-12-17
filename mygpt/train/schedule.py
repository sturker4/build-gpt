"""Module 11 — the learning-rate schedule: linear warmup, then cosine decay, then constant.

YOU write ``get_lr`` below the marker, including the ``def`` line. This docstring is the
CONTRACT. notebook §7 (Task 4) explains the shape and
works out the numbers.

-----------------------------------------------------------------------------------------
get_lr(step: int, cfg) -> float
    step: the optimizer step about to be taken, counted from 0.
    cfg:  any object with attributes warmup_steps, max_steps, max_lr, min_lr (a
          TrainConfig, or a SimpleNamespace in the tests). Assume 0 <= warmup_steps < max_steps.
    Returns the learning rate for that step, a Python float, following build-nanogpt
    (karpathy/build-nanogpt train_gpt2.py, get_lr) exactly.
    Shape (notebook §7 draws it):
      - warmup, step < warmup_steps: rises linearly, so that step 0 already gets
        max_lr / warmup_steps (never 0) and step warmup_steps - 1 gets exactly max_lr;
      - after max_steps (step > max_steps): min_lr, forever;
      - in between (warmup_steps <= step <= max_steps): half a cosine wave, from max_lr at
        step = warmup_steps down to min_lr at step = max_steps; flat at both ends,
        steepest in the middle, and exactly halfway between max_lr and min_lr at the
        midpoint.
    Examples (warmup_steps=715, max_steps=19073, max_lr=6e-4, min_lr=6e-5):
        get_lr(0, cfg) == 6e-4 / 715 (8.39e-7);   get_lr(714, cfg) == 6e-4
        get_lr(9894, cfg) == 3.3e-4 (the midpoint: halfway between max_lr and min_lr)
        get_lr(19073, cfg) == get_lr(30000, cfg) == 6e-5

Allowed: math.
-----------------------------------------------------------------------------------------
"""

import math

# Write your code below this line.

def get_lr(step, cfg):
  max_lr = cfg.max_lr
  r = (step - cfg.warmup_steps) / (cfg.max_steps - cfg.warmup_steps)
  if step <= cfg.warmup_steps-1:
    return max_lr*(step+1)/cfg.warmup_steps
  elif cfg.max_steps > step > cfg.warmup_steps-1:
    return cfg.min_lr + (max_lr - cfg.min_lr)*(0.5 * (1 + math.cos(math.pi * r)))
  else:
    return cfg.min_lr
