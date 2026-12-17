"""Module 06 warm-up rep (Task 0): Module 05's merge from memory, in mygpt/warmups/m06_merge.py.

Expected values are worked by hand (Module 05 notebook §10 "Merging rule").
"""

from mygpt_support.testing import learner_attr



def merge(*a):
    return learner_attr("mygpt.warmups.m06_merge", "merge", "M06")(*a)


class TestWarmupMerge:
    def test_docstring_example(self):
        out = merge([1, 2, 3, 1, 2], (1, 2), 4)
        assert out == [4, 3, 4], (
            f"merge([1, 2, 3, 1, 2], (1, 2), 4): expected [4, 3, 4], observed {out}."
        )

    def test_no_overlap(self):
        # positions 0-1 match -> 9; continue at position 2, which has no right neighbor
        out = merge([5, 5, 5], (5, 5), 9)
        assert out == [9, 5], (
            f"merge([5, 5, 5], (5, 5), 9): expected [9, 5] (occurrences never overlap), observed {out}. "
            f""
        )

    def test_order_inside_pair_matters(self):
        out = merge([2, 1, 2, 1], (1, 2), 7)
        # only position 1-2 is (1, 2): [2, 7, 1]
        assert out == [2, 7, 1], f"merge([2, 1, 2, 1], (1, 2), 7): expected [2, 7, 1], observed {out}"

    def test_edges_and_input_untouched(self):
        assert merge([], (1, 2), 7) == [], "merge of an empty list should be []"
        assert merge([1], (1, 2), 7) == [1], "merge([1], (1, 2), 7) should be [1]: no right neighbor"
        ids = [1, 2, 1, 2]
        out = merge(ids, (1, 2), 7)
        assert out == [7, 7], f"merge([1, 2, 1, 2], (1, 2), 7): expected [7, 7], observed {out}"
        assert ids == [1, 2, 1, 2], f"the input list must not be modified; it is now {ids}."
