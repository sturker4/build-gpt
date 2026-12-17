"""Module 05 warm-up rep (Task 0): CharVocab from memory, in mygpt/warmups/m05_charvocab.py.

Expected values are hand-computed (the same contract as Module 00's CharVocab).
"""

from mygpt_support.testing import learner_attr



def _CharVocab():
    return learner_attr("mygpt.warmups.m05_charvocab", "CharVocab", "M05")


class TestCharVocabWarmup:
    def test_sorted_unique_characters(self):
        v = _CharVocab()("hello world")
        expected = [" ", "d", "e", "h", "l", "o", "r", "w"]  # sorted(set("hello world"))
        assert v.stoi == {c: i for i, c in enumerate(expected)}, (
            f"stoi should number the sorted distinct characters 0, 1, 2, ...\n"
            f"  expected: {dict((c, i) for i, c in enumerate(expected))}\n  observed: {v.stoi}\n"
            f""
        )

    def test_itos_inverts_stoi(self):
        v = _CharVocab()("baab")
        assert v.stoi == {"a": 0, "b": 1}, f"stoi for 'baab': expected {{'a': 0, 'b': 1}}, observed {v.stoi}"
        assert v.itos == {0: "a", 1: "b"}, (
            f"itos should be the inverse of stoi; observed itos={v.itos}."
        )

    def test_encode_returns_list(self):
        v = _CharVocab()("baab")
        out = v.encode("ab")
        assert isinstance(out, list), f"encode must return a Python list, observed {type(out).__name__}"
        assert out == [0, 1], f"encode('ab') with stoi {v.stoi}: expected [0, 1], observed {out}"

    def test_decode(self):
        v = _CharVocab()("baab")
        out = v.decode([1, 0])
        assert out == "ba", f"decode([1, 0]) with itos {v.itos}: expected 'ba', observed {out!r}"

    def test_round_trip_and_len(self):
        text = "Pack my box with five dozen liquor jugs.\n"
        v = _CharVocab()(text)
        s = "box of jugs."
        assert v.decode(v.encode(s)) == s, (
            f"decode(encode(s)) should give back s: s={s!r}, got {v.decode(v.encode(s))!r}. "
            f""
        )
        assert len(v) == len(set(text)), f"len(vocab): expected {len(set(text))}, observed {len(v)}"
