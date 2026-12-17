"""Module 05 — a byte-level BPE tokenizer, written from scratch.

Everything in this file is YOURS to write: there are no ``def`` or ``class`` lines yet.
This docstring is the CONTRACT: the names, signatures and behavior the tests (and Module
06) rely on. Read ``modules/05_bpe_from_scratch/05_bpe_from_scratch.ipynb`` first; it defines every term
used here (byte, UTF-8, pair, merge, rank, round trip) with worked examples.

Only plain Python is allowed in this file (no third-party libraries). ``json`` and
``pathlib`` are imported for you because ``save``/``load`` need them.

CONTRACT
========

Two module-level helper functions
---------------------------------

``get_stats(ids: list[int]) -> dict[tuple[int, int], int]``
    Count every pair of NEIGHBORING ids. Each position ``i`` with ``0 <= i < len(ids)-1``
    contributes one count to the pair ``(ids[i], ids[i+1])``, so overlapping pairs all
    count: ``[1, 1, 1]`` gives ``{(1, 1): 2}``.
    The dict's keys must be in order of each pair's FIRST appearance, scanning left to
    right. Training's tie-break depends on this order.
    Returns ``{}`` for a list with fewer than 2 elements.
    Example: ``get_stats([1, 2, 3, 1, 2]) == {(1, 2): 2, (2, 3): 1, (3, 1): 1}``
    and ``list(get_stats([1, 2, 3, 1, 2]))`` is ``[(1, 2), (2, 3), (3, 1)]`` in that order.

``merge(ids: list[int], pair: tuple[int, int], idx: int) -> list[int]``
    Return a NEW list in which every occurrence of ``pair`` (two neighbors equal to
    ``pair[0]`` then ``pair[1]``) is replaced by the single id ``idx``. Replacements go
    left to right and never overlap: ``merge([5, 5, 5], (5, 5), 9) == [9, 5]``.
    The input list is not modified.
    Example: ``merge([1, 2, 3, 1, 2], (1, 2), 4) == [4, 3, 4]``.

One class
---------

``class BPETokenizer``

    ``BPETokenizer()``  (no arguments)
        Creates an UNTRAINED tokenizer: no merges, and a vocab holding only the 256
        single bytes (id ``i`` stands for the one byte with value ``i``).

    Attributes
        ``merges: dict[tuple[int, int], int]`` — maps a pair of ids to the new id that
            replaces it. New ids are 256, 257, 258, ... in the order the merges were
            learned, and the dict's insertion order IS that order. A merge's id is
            also its RANK: smaller id = learned earlier = applied first by ``encode``.
        ``vocab: dict[int, bytes]`` — maps every id to the bytes it stands for. Ids
            0..255 are the single bytes; for each merge ``(a, b) -> idx``,
            ``vocab[idx] == vocab[a] + vocab[b]``. ``len(vocab) == 256 + len(merges)``.

    ``train(self, text: str, vocab_size: int, verbose: bool = False) -> None``
        Learn exactly ``vocab_size - 256`` merges from ``text`` and REPLACE
        ``self.merges`` and ``self.vocab`` with the result (training twice does not
        accumulate). ``vocab_size >= 256``; ``vocab_size == 256`` means zero merges.
        Rules the tests check (notebook §4 explains BPE training, §7 works an example):
          - Training works on the UTF-8 bytes of ``text``.
          - Each merge picks the most frequent neighboring pair at that moment.
          - TIE-BREAK: among pairs with equal counts, the one that appears first
            (leftmost) wins.
          - The merge learned in round ``r`` (counting from 0) gets id ``256 + r``.
        The text is assumed long enough that every round has at least one pair.
        If ``verbose`` is true, print one line per merge (format is up to you; not tested).
        Example: ``train("aaabdaaabac", 259)`` gives
        ``merges == {(97, 97): 256, (256, 97): 257, (257, 98): 258}``.

    ``encode(self, text: str) -> list[int]``
        Turn ``text`` into token ids using the learned merges. When more than one learned
        merge could apply, the one learned EARLIER (lower id) goes first. Works on ANY
        string, including characters never seen in training (they stay as raw byte ids
        0..255).
        Example (tokenizer trained on "aaabdaaabac", 259): ``encode("aaabdaaabac")``
        is ``[258, 100, 258, 97, 99]``. Untrained: ``encode("hé") == [104, 195, 169]``.

    ``decode(self, ids: list[int]) -> str``
        Turn token ids back into text. Must never raise on any list of valid ids: byte
        sequences that are not valid UTF-8 become the replacement character
        ``"\\ufffd"``.
        Examples: ``decode([104, 105]) == "hi"``; ``decode([195]) == "\\ufffd"``.
        Round trip: ``decode(encode(s)) == s`` for every string ``s``.

    ``save(self, path: str | Path) -> None``
        Write a UTF-8 JSON file at ``path`` (the exact path given; add no extension)
        containing an object with at least the key ``"merges"``: a list of
        ``[a, b]`` pairs in merge order, i.e. element ``k`` is the pair that became id
        ``256 + k``. Other keys are allowed. Example file for the "aaabdaaabac" tokenizer:
        ``{"merges": [[97, 97], [256, 97], [257, 98]]}``

    ``load(cls, path: str | Path) -> BPETokenizer``  — a ``@classmethod``
        Read a file written by ``save`` and return a NEW tokenizer whose ``merges``
        (including their order) and ``vocab`` equal the saved tokenizer's.
        Usage: ``tok2 = BPETokenizer.load("my_tok.json")``.
"""

from __future__ import annotations

import json
from pathlib import Path

# Write your code below this line.

def get_stats(ids):
  stats = {}
  tuples = list(zip(ids, ids[1:]))
  for tup in tuples:
    stats[tup] = stats.get(tup, 0) + 1
  return stats

def merge(ids, pair, idx):
  lst = []
  count = 0
  while count < len(ids) - 1:
    if (ids[count], ids[count+1]) == pair:
      lst.append(idx)
      count += 2
    else:
      lst.append(ids[count])
      count += 1

  if count == (len(ids) - 1):
    lst.append(ids[-1])

  return lst

class BPETokenizer():
  def __init__(self):
    self.merges = {}
    self.vocab = {i: bytes([i]) for i in range(256)}

  def decode(self, ids):
    raw = b"".join(self.vocab[i] for i in ids)
    return raw.decode("utf-8", errors="replace") 

  def train(self, text: str, vocab_size: int, verbose: bool = False):
    self.merges = {}
    self.vocab = {i: bytes([i]) for i in range(256)}
    text_ids = list(text.encode("utf-8"))
    stats = get_stats(text_ids)
    for i in range(vocab_size - 256):
      new_pair = max(stats, key=stats.get)
      del stats[new_pair]
      
      #new merge entry
      new_id = 256 + i 
      self.merges[new_pair] = new_id

      #new vocab entry
      elem1, elem2 = new_pair
      self.vocab[new_id] = self.vocab[elem1] + self.vocab[elem2]
      
      #update text, ids, and stats
      text_ids = merge(text_ids, new_pair, new_id)
      stats = get_stats(text_ids)
      print(f"New merge: ({new_pair}, {new_id})")

  def encode(self, text):
    ids = list(text.encode("utf-8"))
    loop = True
    merges = self.merges
    while loop:
      stop = len(ids) - 1
      counter = 0
      index = 0
      loop = False
      pairs = list(zip(ids, ids[1:]))
      if len(pairs) < 2:
        break
      pair = min(pairs, key=lambda p: merges.get(p, 10**9))
      if pair in merges:
        while counter < stop:
          if pair == (ids[index], ids[index+1]):
            del ids[index+1]
            ids[index] = merges[pair]
            loop = True
          else:
            index += 1  
          counter += 1
          # print(f"ids: {ids}, counter: {counter}, index: {index}")
    return ids

  def save(self, path):
    s = json.dumps({"merges": [k for k in self.merges.keys()]})
    Path(path).write_text(s, encoding="utf-8")

  @classmethod
  def load(cls, path):
    tokenizer = BPETokenizer()
    s = Path(path).read_text(encoding="utf-8")
    raw = json.loads(s)
    pairs = [(elem[0], elem[1]) for elem in raw["merges"]]
    tokenizer.merges = {pair: (256 + i) for i, pair in enumerate(pairs)}
    for pair, idx in tokenizer.merges.items():
      elem1, elem2 = pair
      tokenizer.vocab[idx] = tokenizer.vocab[elem1] + tokenizer.vocab[elem2]

    return tokenizer
