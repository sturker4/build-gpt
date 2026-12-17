"""Module 16 warm-up rep (from memory): Module 00's cross_entropy.

Write this from memory, without opening your Module 00 file or notebook, and without
importing anything from your own packages (a test checks that this file mentions neither
the word "mygpt" nor the Module 00 package). PyTorch's ready-made losses are not allowed:
the tests block ``F.cross_entropy``, ``F.nll_loss``, ``F.log_softmax`` and
``torch.log_softmax`` while your code runs and use them as the oracle. Aim for 10 minutes.

-----------------------------------------------------------------------------------------
cross_entropy(logits: Tensor, targets: Tensor) -> Tensor
    logits:  (N, V) float scores, one row per example, one column per class.
    targets: (N,) int64 class ids, each in 0 .. V-1.
    Returns a scalar (0-dim) tensor: the mean cross-entropy over the N rows (the value
    F.cross_entropy(logits, targets) gives). It must stay finite for logits as large as
    1000 (no inf / nan).
    Examples:
        cross_entropy(tensor([[0., 0., 0., 0.]]), tensor([2])) == ln 4 ~= 1.3863
        cross_entropy(tensor([[1000., 0.]]), tensor([1]))      ~= 1000.0 (finite)
-----------------------------------------------------------------------------------------
"""

import torch

# Write your code below this line.
