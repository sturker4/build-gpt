"""Module 16, Tasks 1-2 — held-out loss and perplexity.

You write both functions, including the ``def`` lines, below the marker at the bottom.
This docstring is the CONTRACT. ``evaluate_loss``'s signature is FROZEN:
Module 17's report compares your checkpoint with OpenAI's GPT-2 through it. notebook §4-§5
explain every rule; the Specification table in notebook §11 restates them.

-----------------------------------------------------------------------------------------
Task 1
evaluate_loss(model, loader, num_batches: int, device: str,
              autocast_dtype: torch.dtype | None) -> float
    model:  a GPT (Module 09), or anything with the same call: ``model(x, y)`` returns
            ``(logits, loss)`` where loss is a scalar tensor (mean cross-entropy over the
            batch's B*T positions), plus ``.training`` / ``.eval()`` / ``.train(mode)``.
    loader: a DataLoaderLite (Module 10) for the VALIDATION split, or anything with
            ``reset()`` and ``next_batch() -> (x, y)``, x and y (B, T) int64 on the CPU.
    num_batches: how many batches to average, >= 1 (raise ValueError otherwise).
    device: where the model lives, e.g. "cpu", "cuda", "cuda:1", "mps".
    autocast_dtype: None -> run in the model's own precision (fp32);
            e.g. torch.bfloat16 -> every forward pass runs under autocast with that
            dtype, for the device's TYPE ("cuda:1" -> "cuda").
    Returns the plain mean of exactly ``num_batches`` batch losses, as a Python float.
    Rules the tests check (the same every call, so two calls are comparable):
        - every call starts from the loader's first batch (the loader is reset before
          any batch is taken), so repeated calls see the same batches;
        - both x and y reach the model, on ``device``;
        - evaluation mode, and no graph recorded;
        - the model is left in the mode it had before the call (train stays train,
          eval stays eval), even if something raised in between.
    Example: a "model" whose loss is the batch's mean x value, and a loader whose
    batches have mean x 1.0, 2.0, 6.0, ... -> evaluate_loss(..., num_batches=3, ...) == 3.0,
    and calling it again gives 3.0 again.

Task 2
perplexity(mean_loss: float) -> float
    mean_loss: a mean cross-entropy in NATS (natural log), a float or a 0-dim tensor.
    Returns exp(mean_loss) as a Python float.
    Examples: perplexity(0.0) == 1.0; perplexity(math.log(4)) ~= 4.0;
              perplexity(math.log(50257)) ~= 50257.0.
-----------------------------------------------------------------------------------------
"""

import math

import torch

# Write your code below this line.
