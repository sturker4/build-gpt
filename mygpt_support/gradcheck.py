"""Gradient-checking helpers for Module 03 (PROVIDED — nothing here is learner-owned).

Use these in the notebook to compare your hand-derived gradients with PyTorch's
automatic differentiation, one intermediate at a time. They must NOT be imported by
``mygpt/lm_warmup/mlp_manual.py`` (a test scans that file): your backward pass has to stand
on its own, and this module is only the referee.

    from mygpt_support.gradcheck import cmp, autograd_reference
    loss_ref, ref = autograd_reference(params, Xb, Yb)
    cmp("dlogits", my_grads["dlogits"], ref["dlogits"])
    cmp("W2", my_grads["W2"], ref["W2"])

``cmp`` follows Karpathy's helper of the same name (nn-zero-to-hero,
makemore_part4_backprop.ipynb).
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

PARAM_KEYS = ("C", "W1", "b1", "W2", "b2")
INTERMEDIATE_KEYS = ("dlogits", "dh", "dhpreact", "dembcat", "demb")


def cmp(name: str, dt: torch.Tensor, t: torch.Tensor) -> bool:  # PROVIDED — do not edit
    """Print whether a manual gradient ``dt`` matches a reference gradient.

    Args:
        name: a label for the printout, e.g. ``"dhpreact"``.
        dt: your hand-computed gradient.
        t: either a tensor whose ``.grad`` holds the reference gradient (Karpathy's style:
            a tensor you ran ``.backward()`` through), or the reference gradient itself
            (for example an entry of the dict returned by ``autograd_reference``).

    Prints ``exact`` (bitwise equal), ``approximate`` (``torch.allclose`` at default
    tolerances) and ``maxdiff`` (largest absolute difference). Returns the approximate flag.
    """
    ref = t.grad if getattr(t, "grad", None) is not None else t
    if getattr(t, "requires_grad", False) and t.grad is None:
        raise ValueError(f"{name}: the reference tensor has requires_grad but no .grad (did you call .backward()?)")
    if tuple(dt.shape) != tuple(ref.shape):
        print(f"{name:15s} | SHAPE MISMATCH: yours {tuple(dt.shape)} vs reference {tuple(ref.shape)}")
        return False
    dt_c = dt.detach().to(ref.dtype)
    ex = bool(torch.all(dt_c == ref).item())
    app = bool(torch.allclose(dt_c, ref))
    maxdiff = (dt_c - ref).abs().max().item() if ref.numel() else 0.0
    print(f"{name:15s} | exact: {str(ex):5s} | approximate: {str(app):5s} | maxdiff: {maxdiff:.3e}")
    return app


def autograd_reference(params: dict, X: torch.Tensor, Y: torch.Tensor) -> tuple[float, dict]:  # PROVIDED — do not edit
    """Differentiate the learner's own forward pass and return its gradients.

    The derivative oracle is PyTorch's library cross-entropy and automatic differentiation,
    which your ``mlp_manual.py`` may not use. The architecture comes from YOUR forward,
    not an implementation hidden in this helper. Independent fixed forward examples in
    the tests check the architecture separately. Original ``params`` are never modified.

    Args:
        params: dict with keys C (V, E), W1 (T*E, H), b1 (H,), W2 (H, V), b2 (V,), any
            floating dtype (float64 recommended for exact comparisons).
        X: (N, T) int64 context ids.  Y: (N,) int64 target ids.

    Returns:
        ``(loss, grads)``: ``loss`` is a Python float (mean cross-entropy); ``grads`` maps
        each parameter name to d(loss)/d(param), and each intermediate name in
        ``INTERMEDIATE_KEYS`` ("dlogits", "dh", "dhpreact", "dembcat", "demb") to
        d(loss)/d(that intermediate). Every entry is a plain (detached) tensor with the
        shape of the thing it is the gradient of.
    """
    from mygpt_support.testing import learner_attr

    forward = learner_attr("mygpt.lm_warmup.mlp_manual", "forward", "M03")
    with torch.enable_grad():
        p = {k: params[k].detach().clone().requires_grad_(True) for k in PARAM_KEYS}
        _, cache = forward(p, X, Y)
        inter = {name: cache[name[1:]] for name in INTERMEDIATE_KEYS}
        detached = [name for name, value in inter.items() if not value.requires_grad]
        if detached:
            raise ValueError(
                f"Your forward disconnected {detached} from its input parameters. Use ordinary tensor "
                "operations without detach/no_grad inside forward; the checker controls tracking. "
                "See Module 03 notebook §8."
            )
        for value in inter.values():
            value.retain_grad()
        loss = F.cross_entropy(cache["logits"], Y)
        loss.backward()
        unused = [k for k in PARAM_KEYS if p[k].grad is None]
        if unused:
            raise ValueError(f"Your forward did not connect parameters {unused} to the logits. See Module 03 Task 4.")
        disconnected = [name for name, value in inter.items() if value.grad is None]
        if disconnected:
            raise ValueError(
                f"Cached intermediates {disconnected} were not used to form the logits. Return the same "
                "tensors used by your forward, not newly recomputed copies. See Module 03 Task 4."
            )
        grads = {k: p[k].grad.detach() for k in PARAM_KEYS}
        grads.update({name: value.grad.detach() for name, value in inter.items()})
    return loss.item(), grads
