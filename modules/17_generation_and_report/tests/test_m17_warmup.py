"""Module 17 warm-up rep (Task 0): one greedy step from memory (mygpt/warmups/m17_greedy_step.py).

Checked on Module 09's weightless rule model (hand-computed answers in comments), so no other module is needed.
"""

import inspect

import torch
import torch.nn as nn
import torch.nn.functional as F

from mygpt_support.testing import learner_attr

MOD = "mygpt.warmups.m17_greedy_step"


def step(*args):
    return learner_attr(MOD, "greedy_next_token", "M17 warm-up")(*args)


class _RuleModel(nn.Module):
    """Next token at position t = (first + token_t + t + 1) % 10 of its context, one-hot; refuses > block_size."""

    def __init__(self, block_size=4):
        super().__init__()
        self.config = type("Cfg", (), {"block_size": block_size, "vocab_size": 10})()
        self.grad_modes = []

    def forward(self, idx, targets=None):
        B, T = idx.shape
        assert T <= self.config.block_size, f"context of {T} tokens > block_size {self.config.block_size}"
        self.grad_modes.append(torch.is_grad_enabled())
        return F.one_hot((idx[:, :1] + idx + torch.arange(T) + 1) % 10, 10).float(), None


class TestWarmup:
    def test_written_from_memory(self):
        import mygpt.warmups.m17_greedy_step as m

        src = inspect.getsource(m)
        assert "mygpt.generate" not in src and "from mygpt" not in src, (
            "write the step from memory in this file; do not import it from mygpt/generate.py (or mention it)"
        )
        step(_RuleModel(4).eval(), torch.tensor([[1, 2]]))

    def test_short_context_shape_and_value(self):
        out = step(_RuleModel(4).eval(), torch.tensor([[3, 1], [2, 2]]))
        # [3 1] -> 3 + 1 + 2 = 6;  [2 2] -> 2 + 2 + 2 = 6
        assert torch.is_tensor(out) and tuple(out.shape) == (2, 1) and out.dtype == torch.long, (
            f"expected a (B, 1) = (2, 1) int64 tensor; observed {tuple(getattr(out, 'shape', ()))} "
            f"{getattr(out, 'dtype', type(out))}. keepdim=True keeps the column."
        )
        assert out.view(-1).tolist() == [6, 6], f"expected [[6], [6]], observed {out.tolist()}"

    def test_crops_to_last_block_size_tokens(self):
        m = _RuleModel(4).eval()
        try:
            out = step(m, torch.tensor([[3, 1, 4, 1, 5, 9], [2, 7, 1, 8, 2, 8]]))
        except AssertionError as e:
            raise AssertionError(f"the model was fed more than block_size=4 tokens ({e}).") from None
        # last 4: [4 1 5 9] -> 4 + 9 + 4 = 17 -> 7;  [1 8 2 8] -> 1 + 8 + 4 = 13 -> 3
        assert out.view(-1).tolist() == [7, 3], (
            f"expected [[7], [3]] (last 4 tokens, argmax at the LAST position); observed {out.tolist()}. "
            f"[[8], [4]] means the FIRST 4 tokens were kept."
        )

    def test_no_gradients_recorded(self):
        m = _RuleModel(4)
        step(m, torch.tensor([[1, 2, 3]]))
        assert m.grad_modes and not any(m.grad_modes), "run the model under torch.no_grad() (decorator or with-block)"
