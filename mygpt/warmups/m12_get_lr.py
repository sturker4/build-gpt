"""Module 12 warm-up rep (from memory): Module 11's learning-rate schedule.

Write this from memory, without opening your Module 11 files or notebook, and without
importing anything from the mygpt package (a test checks the import statements). Aim for
10 minutes. Unlike Module 11's get_lr(step, cfg), this version takes the four numbers as
plain arguments.

-----------------------------------------------------------------------------------------
get_lr(step: int, warmup_steps: int, max_steps: int, max_lr: float, min_lr: float) -> float
    Assume 0 <= warmup_steps < max_steps. Returns a Python float:
      - step < warmup_steps:  linear warmup; step 0 gets max_lr / warmup_steps (never 0)
        and step warmup_steps - 1 gets exactly max_lr;
      - step > max_steps:     min_lr;
      - otherwise:            cosine decay from max_lr (at step = warmup_steps) to min_lr
        (at step = max_steps) along half a cosine wave: flat at both ends, steepest in
        the middle, halfway between max_lr and min_lr at the midpoint.
    Examples (warmup 10, max_steps 110, max_lr 1e-3, min_lr 1e-4):
        get_lr(0, 10, 110, 1e-3, 1e-4)   == 1e-4       (1e-3 * 1 / 10)
        get_lr(9, 10, 110, 1e-3, 1e-4)   == 1e-3
        get_lr(35, 10, 110, 1e-3, 1e-4)  ~= 8.68e-4    (a quarter of the way: still near max_lr)
        get_lr(60, 10, 110, 1e-3, 1e-4)  == 5.5e-4     (halfway through the decay)
        get_lr(85, 10, 110, 1e-3, 1e-4)  ~= 2.32e-4    (three quarters: already near min_lr)
        get_lr(500, 10, 110, 1e-3, 1e-4) == 1e-4
-----------------------------------------------------------------------------------------
"""

import math

# Write your code below this line.

def get_lr(step: int, warmup_steps: int, max_steps: int, max_lr: float, min_lr: float):
  r = (step - warmup_steps) / (max_steps - warmup_steps)
  if step < warmup_steps:
    return max_lr * (step+1)/(warmup_steps)
  elif step < max_steps:
    return min_lr + (0.5 * (1 + math.cos(math.pi * r)))*(max_lr-min_lr)
  else:
    return min_lr
