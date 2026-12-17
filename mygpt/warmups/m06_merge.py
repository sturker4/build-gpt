"""Module 06 warm-up rep — rebuild Module 05's ``merge`` from memory.

Write it without looking at ``mygpt/tokenizer/bpe.py``. Aim for 5–10 minutes.

CONTRACT
========

``merge(ids: list[int], pair: tuple[int, int], idx: int) -> list[int]``
    Return a NEW list in which every occurrence of ``pair`` (two neighbors equal to
    ``pair[0]`` then ``pair[1]``, in that order) is replaced by the single id ``idx``.
    Scan left to right; after a replacement, continue AFTER the second element of the
    pair, so occurrences never overlap. The input list is not modified.

    Examples
        merge([1, 2, 3, 1, 2], (1, 2), 4) == [4, 3, 4]
        merge([5, 5, 5], (5, 5), 9)       == [9, 5]
        merge([2, 1], (1, 2), 7)          == [2, 1]     # order inside the pair matters
        merge([], (1, 2), 7)              == []
"""

from __future__ import annotations

# Write your code below this line.

def merge(ids: list[int], pair: tuple[int, int], idx: int):
  newlst = []
  count = 0
  ids1 = list(ids) + [-1]
  pairs = list(zip(ids1, ids1[1:]))
  while count < len(ids1) - 1:
    if pairs[count] == pair:
      newlst.append(idx)
      count += 2
    else:
      newlst.append(pairs[count][0])
      count += 1
  
  return newlst

