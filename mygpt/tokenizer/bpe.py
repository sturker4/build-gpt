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
