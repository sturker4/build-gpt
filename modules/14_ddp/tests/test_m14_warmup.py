"""Module 14 warm-up rep (Task 0): param_groups from memory (mygpt/warmups/m14_param_groups.py).

Expected groups are worked out by hand from the rule in the contract (Module 09's
configure_optimizers rule, the same as build-nanogpt train_gpt2.py L179-190: decay every
parameter with dim >= 2, nothing else), on two toy models built here.
"""

import ast
import inspect

import torch
from torch import nn

from mygpt_support.testing import learner_attr

MOD = "mygpt.warmups.m14_param_groups"


def param_groups(*args, **kwargs):
    return learner_attr(MOD, "param_groups", "M14 warm-up")(*args, **kwargs)


class Tied(nn.Module):
    """An embedding whose table is also the output layer's weight (like GPT's wte/lm_head)."""

    def __init__(self):
        super().__init__()
        self.emb = nn.Embedding(5, 3)
        self.head = nn.Linear(3, 5, bias=False)
        self.head.weight = self.emb.weight
        self.norm = nn.LayerNorm(3)


def ids(ps):
    return [id(p) for p in ps]


class TestWarmup:
    def test_written_from_memory(self):
        param_groups(nn.Linear(2, 2), 0.1)  # must exist and run
        import mygpt.warmups.m14_param_groups as m

        found = []
        for node in ast.walk(ast.parse(inspect.getsource(m))):
            if isinstance(node, ast.Import):
                found += [a.name for a in node.names if a.name.split(".")[0] == "mygpt"]
            elif isinstance(node, ast.ImportFrom) and (node.level > 0 or (node.module or "").split(".")[0] == "mygpt"):
                found.append("." * node.level + (node.module or ""))
        assert not found, f"the warm-up must not import from the mygpt package (found {found})."

    def test_two_groups_by_dimension(self):
        lin, norm = nn.Linear(3, 4), nn.LayerNorm(4)
        model = nn.Sequential(lin, norm)
        groups = param_groups(model, 0.1)
        assert isinstance(groups, list) and len(groups) == 2, f"expected a list of 2 dicts, observed {groups!r}"
        assert ids(groups[0]["params"]) == ids([lin.weight]) and groups[0]["weight_decay"] == 0.1, (
            f"group 0 should be [the (4, 3) Linear weight] with weight_decay 0.1; observed shapes "
            f"{[tuple(p.shape) for p in groups[0]['params']]}, weight_decay {groups[0].get('weight_decay')}. "
            f""
        )
        assert ids(groups[1]["params"]) == ids([lin.bias, norm.weight, norm.bias]) and groups[1]["weight_decay"] == 0.0, (
            f"group 1 should be [Linear bias, LayerNorm weight, LayerNorm bias] (in named_parameters order) with "
            f"weight_decay 0.0; observed shapes {[tuple(p.shape) for p in groups[1]['params']]}."
        )

    def test_tied_once_frozen_skipped_and_usable(self):
        m = Tied()
        m.norm.bias.requires_grad_(False)
        groups = param_groups(m, 0.05)
        assert ids(groups[0]["params"]) == ids([m.emb.weight]) and ids(groups[1]["params"]) == ids([m.norm.weight]), (
            f"the tied table must appear once (group 0) and the frozen LayerNorm bias not at all; observed group sizes "
            f"{len(groups[0]['params'])}, {len(groups[1]['params'])}."
        )
        opt = torch.optim.AdamW(groups, lr=1e-3)  # AdamW refuses a parameter that appears twice
        assert [g["weight_decay"] for g in opt.param_groups] == [0.05, 0.0]
