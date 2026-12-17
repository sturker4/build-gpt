"""Module 05 warm-up rep — rebuild Module 00's ``CharVocab`` from memory.

Write it without looking at ``mygpt/foundations/tensors.py``. Aim for 5–10 minutes.

CONTRACT
========

``class CharVocab``

    ``CharVocab(text: str)``
        Collect the distinct characters of ``text``, sort them with Python's default
        ordering (``sorted``), and number them 0, 1, 2, ... in that order.

    Attributes
        ``stoi: dict[str, int]`` — character -> id.
        ``itos: dict[int, str]`` — id -> character (the inverse of ``stoi``).

    Methods
        ``encode(self, s: str) -> list[int]`` — one id per character of ``s``
            (every character of ``s`` is assumed to be in the vocabulary).
        ``decode(self, ids: list[int]) -> str`` — the inverse of ``encode``.
        ``__len__(self) -> int`` — the number of distinct characters.

    Example
        v = CharVocab("baab")
        v.stoi == {"a": 0, "b": 1};  v.itos == {0: "a", 1: "b"}
        v.encode("ab") == [0, 1];    v.decode([1, 0]) == "ba";    len(v) == 2
"""

from __future__ import annotations

# Write your code below this line.

class CharVocab:
  def __init__(self, text):
    self.stoi = {}
    self.itos = {}

    for idx, char in enumerate(sorted(set(text))):
      self.stoi[char] = idx
      self.itos[idx] = char

  def encode(self, s):
    return [self.stoi[char] for char in s]

  def decode(self, ids):
    return "".join(self.itos[idx] for idx in ids)

  def __len__(self):
    return len(self.stoi)
