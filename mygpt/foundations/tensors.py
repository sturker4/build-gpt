"""Module 00 — tensors, shapes, and four small building blocks of a language model.

Everything in this file is YOURS to write. Each function below has a full docstring
that says what it receives, what it returns, and the exact shapes and dtypes. The body
is a single ``raise NotImplementedError("M00: ...")`` line that you replace.

Read ``modules/00_setup_and_tensors/00_setup_and_tensors.ipynb`` first; it explains every term used here.

Shape table (see notebook §"Concepts" for what B, T, C, N, V mean)
----------------------------------------------------------------

| Object                         | Shape             | dtype             |
|--------------------------------|-------------------|-------------------|
| ``idx`` (class labels/ids)     | ``(N,)``          | int64             |
| ``one_hot(idx, V)``            | ``(N, V)``        | float32           |
| ``softmax(x, dim)``            | same as ``x``     | same as ``x``     |
| ``logits``                     | ``(N, V)``        | float32           |
| ``targets``                    | ``(N,)``          | int64             |
| ``cross_entropy(...)``         | ``()`` (a scalar) | float32           |
| ``tokens`` (whole text as ids) | ``(L,)``          | int64             |
| ``get_batch`` -> ``x``, ``y``  | ``(B, T)`` each   | int64             |

Rules for this module:
    You may use any ``torch`` tensor operation EXCEPT the three ready-made answers:
    PyTorch's own softmax, one-hot and cross-entropy (as functions in ``torch.nn``'s
    helper submodule, as tensor methods, or as ``nn`` classes). Tests use those only
    as oracles to check YOUR versions. A test inspects this file's source text and
    fails if it finds their names, so do not even mention them in comments here;
    notebook §"Specification" lists them.
"""

from __future__ import annotations

import torch
from torch import Tensor


# ── Class exercise ────────────────────────────────────────────────────────────


class CharVocab:
    """A character-level vocabulary: a two-way mapping between characters and integers.

    Given a text, collect every distinct character that appears in it, sort the
    characters, and number them 0, 1, 2, ... in that sorted order. Provide the map in
    both directions and use it to turn strings into lists of integers and back.

    Example (do this one by hand):
        text = "baab"  -> distinct characters {"a", "b"} -> sorted ["a", "b"]
        stoi == {"a": 0, "b": 1}
        itos == {0: "a", 1: "b"}
        encode("ab")   -> [0, 1]
        decode([1, 0]) -> "ba"
        len(vocab)     -> 2

    Attributes:
        stoi: dict mapping each character (a length-1 ``str``) to its integer id.
        itos: dict mapping each integer id back to its character.
    """

    def __init__(self, text: str) -> None:
        """Build ``self.stoi`` and ``self.itos`` from the distinct characters of ``text``.

        Args:
            text: any string. Characters are ordered by Python's default sort of
                one-character strings (``sorted(...)``), so ``"\\n"`` and ``" "`` come
                before letters, and uppercase letters before lowercase.
        """
        chars = sorted(set(text))
        self.stoi = {c: i for i, c in enumerate(chars)}
        self.itos = {i: c for i, c in enumerate(chars)}
    def encode(self, s: str) -> list[int]:
        """Turn a string into the list of integer ids of its characters, in order.

        Args:
            s: a string containing only characters seen in the constructor's text.
        Returns:
            A Python list of ints with ``len(s)`` entries.
        """
        return [self.stoi[x] for x in s]

    def decode(self, ids: list[int]) -> str:
        """Turn a list of integer ids back into the string they came from.

        Args:
            ids: a list of ints, each a key of ``self.itos``.
        Returns:
            A string with ``len(ids)`` characters such that ``decode(encode(s)) == s``.
        """
        return "".join([self.itos[x] for x in ids]) 

    def __len__(self) -> int:
        """Number of distinct characters (so that ``len(vocab)`` works)."""
        return len(self.stoi)

# ── Frozen interface ───────────────────────────────────────────


def one_hot(idx: Tensor, num_classes: int) -> Tensor:
    """Turn integer class ids into one-hot rows.

    Row ``i`` of the output is all zeros except for a single ``1.0`` at column
    ``idx[i]``.

    Example:
        idx = tensor([0, 2, 1]), num_classes = 3
        -> tensor([[1., 0., 0.],
                   [0., 0., 1.],
                   [0., 1., 0.]])

    Args:
        idx: integer ids, shape ``(N,)``, dtype int64. Every value is in
            ``0 <= idx[i] < num_classes``.
        num_classes: the number of columns ``V`` in the result.
    Returns:
        A tensor of shape ``(N, num_classes)`` and dtype ``torch.float32`` in which each
        row sums to exactly 1.
    Shapes:
        ``(N,)`` int64 -> ``(N, V)`` float32
    """
    z = torch.zeros(len(idx), num_classes)
    a = torch.arange(len(idx))
    z[a,idx] = 1
    return z


def softmax(x: Tensor, dim: int) -> Tensor:
    """Turn a tensor of scores into probabilities along one dimension.

    Along the chosen ``dim``, every entry becomes ``exp(x_i) / sum_j exp(x_j)``, so the
    entries along that dimension are positive and sum to 1. All other dimensions are
    left alone (each "slice" along ``dim`` is normalized independently).

    Numerical requirement (notebook §4 "the stability trick"): the output must stay finite
    for inputs around 1000, where ``exp`` of the raw input overflows to ``inf``. The
    tests feed such inputs.

    Example:
        x = tensor([1., 2., 3.]), dim = 0
        -> tensor([0.090031, 0.244728, 0.665241])   (sums to 1)

    Args:
        x: any floating-point tensor.
        dim: which dimension to normalize over. May be negative (``-1`` = last).
    Returns:
        A tensor with the same shape and dtype as ``x``.
    Shapes:
        same in, same out
    """
    themax = x.max(dim=dim, keepdim=True).values
    reduced = x - themax
    exp = torch.exp(reduced)
    final = exp / exp.sum(dim=dim, keepdim=True)
    return final


def cross_entropy(logits: Tensor, targets: Tensor) -> Tensor:
    """Mean negative log-likelihood of the correct classes.

    Definition (notebook §4 "Cross-entropy"): the mean over the ``N`` rows of ``-log p_i``,
    where ``p_i`` is the softmax probability that row ``logits[i]`` gives to its
    correct class ``targets[i]``.

    Example:
        logits  = tensor([[1., 2., 3.],
                          [0., 0., 0.]])
        targets = tensor([2, 0])
        row 0: probability of class 2 is 0.665241 -> -log = 0.407606
        row 1: all three classes get 1/3          -> -log = 1.098612
        mean = 0.753109

    Args:
        logits: raw scores, shape ``(N, V)``, float32. One row per example, one column
            per class. Not probabilities yet.
        targets: the correct class id for each row, shape ``(N,)``, int64.
    Returns:
        A 0-dimensional (scalar) float32 tensor: the mean defined above.
    Shapes:
        ``(N, V)`` float32, ``(N,)`` int64 -> ``()`` float32
    Numerical note:
        The tests only use moderate logits, so ``-log`` of a softmax probability is
        fine here. notebook §"Cross-entropy" explains why real training code computes
        log-probabilities more carefully.
    """
    softs = softmax(logits, -1)
    losses = -torch.log(softs[torch.arange(len(targets)), targets])
    print(losses)
    return torch.mean(losses)

def get_batch(
    tokens: Tensor, block_size: int, batch_size: int, generator: torch.Generator
) -> tuple[Tensor, Tensor]:
    """Sample a batch of training windows from a long 1-D stream of token ids.

    Row ``b`` of ``x`` is a window of ``block_size`` consecutive tokens that starts at a
    random position of ``tokens``; row ``b`` of ``y`` is the same window shifted one
    position to the right, so that ``y[b, t]`` is "the token that comes right after
    ``x[b, t]``".

    Rules the tests check (notebook §6):
        - every start position that leaves room for the shifted window can occur, and
          no other;
        - all randomness comes from ``generator``: the same seed gives the same batch.

    Example:
        tokens = tensor([10, 11, 12, 13, 14, 15]), block_size = 3
        a start position i = 2 gives x row [12, 13, 14] and y row [13, 14, 15].
        Valid start positions are 0, 1, 2 only (i = 3 would need tokens[6], which
        does not exist), i.e. ``0 <= i <= len(tokens) - block_size - 1``.

    Args:
        tokens: 1-D int64 tensor of length ``L`` (the whole text as ids).
        block_size: ``T``, the number of tokens per window.
        batch_size: ``B``, the number of windows to return.
        generator: a ``torch.Generator``, the only source of randomness for the start
            positions.
    Returns:
        ``(x, y)``: two int64 tensors, each of shape ``(B, T)``.
    Shapes:
        ``(L,)`` int64 -> ``(B, T)`` int64, ``(B, T)`` int64
    """
    idx = torch.randint(0, len(tokens) - block_size, (batch_size,), generator=generator)
    x = torch.stack([tokens[i : i + block_size] for i in idx])
    y = torch.stack([tokens[i+1 : i + block_size + 1] for i in idx])
    return x, y

