"""Module 14 warm-up rep (from memory): Module 09's two optimizer parameter groups.

Write this from memory, without opening your Module 09 files or notebook, and without
importing anything from the mygpt package (a test checks the import statements). Aim for
10 minutes. Module 14 builds the optimizer from the UNWRAPPED model for exactly this
reason: the groups are chosen by looking at each parameter.

-----------------------------------------------------------------------------------------
param_groups(model: torch.nn.Module, weight_decay: float) -> list[dict]
    Returns exactly two dicts, in this order, ready for torch.optim.AdamW(groups, lr=...):
        {"params": [every parameter with 2 or more dimensions], "weight_decay": weight_decay}
        {"params": [every parameter with fewer than 2 dimensions], "weight_decay": 0.0}
    Only parameters with requires_grad=True. Each parameter appears exactly once, in the
    order model.named_parameters() yields them (which lists a shared, "tied", parameter
    only once). The lists hold the Parameter objects themselves, not copies.
    Example: for nn.Sequential(nn.Linear(3, 4), nn.LayerNorm(4)) with weight_decay 0.1:
        group 0: [linear.weight (4, 3)]                      weight_decay 0.1
        group 1: [linear.bias (4,), norm.weight (4,), norm.bias (4,)]   weight_decay 0.0
-----------------------------------------------------------------------------------------
"""

import torch

# Write your code below this line.

def param_groups(model: torch.nn.Module, weight_decay: float):
  out_2d = {"params":[], "weight_decay": weight_decay}
  out_1d = {"params":[], "weight_decay": 0.0}
  for _, parameter in model.named_parameters():
    if parameter.requires_grad == True and parameter.dim() > 1:
      out_2d["params"] += [parameter]
    elif parameter.requires_grad == True:
      out_1d["params"] += [parameter]

  return [out_2d, out_1d]
