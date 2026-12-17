"""Module 05 tests for mygpt/tokenizer/bpe.py (get_stats, merge, BPETokenizer).

Where the expected values come from:
- Small examples (get_stats, merge, "aaabdaaabac") are worked by hand in notebook §7 and §10.
- Everything in tests/fixtures/*.json was produced by Karpathy's minbpe BasicTokenizer
  (commit pinned in tests/fixtures/PROVENANCE.md), which uses the same counting,
  tie-break, merging and encoding rules as the notebook specification.

Failure messages say what was compared and what was observed. They never say how to fix the code.
"""

from __future__ import annotations

import ast
import inspect
import json
import sys
from pathlib import Path

import pytest

from mygpt_support.data import load_tinyshakespeare
from mygpt_support.testing import learner_attr

FIXTURES = Path(__file__).resolve().parent / "fixtures"
MOD = "mygpt.tokenizer.bpe"


def _fixture(name: str) -> dict:
    return json.loads((FIXTURES / name).read_text(encoding="utf-8"))


SHAKES = _fixture("shakespeare_20k_v512.json")
WIKI = _fixture("wikipedia_aaabdaaabac.json")
UNI = _fixture("unicode_v300.json")
EDGE = _fixture("edge_cases.json")


def get_stats(*a):
    return learner_attr(MOD, "get_stats", "M05")(*a)


def merge(*a):
    return learner_attr(MOD, "merge", "M05")(*a)


def BPE():
    return learner_attr(MOD, "BPETokenizer", "M05")


def trained(text: str, vocab_size: int):
    tok = BPE()()
    tok.train(text, vocab_size)
    return tok


_CACHE: dict = {}


def shakespeare_tok():
    """Train once on the first 20,000 characters (about a second) and reuse it.

    Called inside test bodies (not as a pytest fixture) so that a missing name shows up
    as a test FAILURE with NotImplementedError rather than a setup error.
    """
    if "tok" not in _CACHE:
        _CACHE["text"] = load_tinyshakespeare()[: SHAKES["train_chars"]]
        _CACHE["tok"] = trained(_CACHE["text"], SHAKES["vocab_size"])
    return _CACHE["tok"]


def as_pairs(merges_json: list) -> list[tuple[int, int]]:
    return [tuple(p) for p in merges_json]


def first_mismatch(observed: list, expected: list) -> str:
    for i, (o, e) in enumerate(zip(observed, expected)):
        if o != e:
            return f"first difference at position {i}: observed {o}, expected {e}"
    if len(observed) != len(expected):
        return f"lengths differ: observed {len(observed)}, expected {len(expected)}"
    return "no difference"


# ── Rule enforcement ──────────────────────────────────────────────────────────


def test_only_standard_library_imports():
    """BPE is built from plain Python here; no tokenizer libraries."""
    mod = __import__(MOD, fromlist=["_"])
    tree = ast.parse(inspect.getsource(mod))
    imported = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported |= {a.name.split(".")[0] for a in node.names}
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
            imported.add(node.module.split(".")[0])
    non_std = sorted(m for m in imported if m not in sys.stdlib_module_names)
    assert not non_std, (
        f"mygpt/tokenizer/bpe.py imports {non_std}. Module 05 allows only Python's standard "
        "library (notebook §10 'Allowed'); the point is to build BPE yourself."
    )


# ── Task 1: get_stats ─────────────────────────────────────────────────────────


class TestGetStats:
    def test_docstring_example(self):
        out = get_stats([1, 2, 3, 1, 2])
        assert isinstance(out, dict), f"get_stats must return a dict, observed {type(out).__name__}"
        assert out == {(1, 2): 2, (2, 3): 1, (3, 1): 1}, (
            f"get_stats([1, 2, 3, 1, 2]): expected {{(1, 2): 2, (2, 3): 1, (3, 1): 1}}, observed {out}. "
            f""
        )

    def test_key_order_is_first_appearance(self):
        out = get_stats([7, 8, 9, 7, 3, 8, 9])
        # pairs left to right: (7,8) (8,9) (9,7) (7,3) (3,8) (8,9)
        expected_order = [(7, 8), (8, 9), (9, 7), (7, 3), (3, 8)]
        assert list(out) == expected_order, (
            f"the dict's keys must appear in order of first appearance (left to right).\n"
            f"  expected key order: {expected_order}\n  observed key order: {list(out)}\n"
            f"Training's tie-break depends on this order."
        )
        assert out[(8, 9)] == 2

    def test_overlapping_pairs_all_count(self):
        assert get_stats([1, 1, 1]) == {(1, 1): 2}, (
            f"get_stats([1, 1, 1]): every neighboring position counts, so (1, 1) appears 2 times; "
            f"observed {get_stats([1, 1, 1])}."
        )
        assert get_stats([5, 5, 5, 5]) == {(5, 5): 3}, f"get_stats([5, 5, 5, 5]) observed {get_stats([5, 5, 5, 5])}, expected {{(5, 5): 3}}"

    def test_short_inputs(self):
        assert get_stats([]) == {}, f"get_stats([]) should be {{}}, observed {get_stats([])}"
        assert get_stats([42]) == {}, f"get_stats([42]) should be {{}} (no pairs), observed {get_stats([42])}"


# ── Task 2: merge ─────────────────────────────────────────────────────────────


class TestMerge:
    def test_docstring_example(self):
        out = merge([1, 2, 3, 1, 2], (1, 2), 4)
        assert out == [4, 3, 4], (
            f"merge([1, 2, 3, 1, 2], (1, 2), 4): expected [4, 3, 4], observed {out}."
        )

    def test_left_to_right_without_overlap(self):
        cases = [([5, 5, 5], [9, 5]), ([5, 5, 5, 5], [9, 9]), ([5, 5, 5, 5, 5], [9, 9, 5])]
        for ids, expected in cases:
            out = merge(ids, (5, 5), 9)
            assert out == expected, (
                f"merge({ids}, (5, 5), 9): expected {expected}, observed {out}. After a replacement "
                f"the scan continues after the pair's second element."
            )

    def test_edges_of_the_list(self):
        cases = [
            ([1, 2], (1, 2), [4]),          # the whole list is one pair
            ([2, 1], (1, 2), [2, 1]),       # order matters: (2, 1) is not (1, 2)
            ([3, 1], (1, 2), [3, 1]),       # last element matches pair[0] but has no neighbor
            ([1], (1, 2), [1]),
            ([], (1, 2), []),
        ]
        for ids, pair, expected in cases:
            out = merge(ids, pair, 4)
            assert out == expected, (
                f"merge({ids}, {pair}, 4): expected {expected}, observed {out}."
            )

    def test_input_list_not_modified(self):
        ids = [1, 2, 3, 1, 2]
        merge(ids, (1, 2), 4)
        assert ids == [1, 2, 3, 1, 2], (
            f"merge must return a new list and leave its input alone; the input became {ids}. "
            f""
        )

    def test_returns_list(self):
        out = merge([1, 2], (1, 2), 4)
        assert isinstance(out, list), f"merge must return a list, observed {type(out).__name__}"


# ── Task 3: BPETokenizer() and decode ─────────────────────────────────────────


class TestBaseTokenizer:
    def test_untrained_state(self):
        tok = BPE()()
        assert tok.merges == {}, f"a new BPETokenizer() should have merges == {{}}, observed {tok.merges!r}"
        expected = {i: bytes([i]) for i in range(256)}
        assert tok.vocab == expected, (
            f"a new BPETokenizer() should have vocab == {{i: bytes([i]) for i in range(256)}}; "
            f"observed {len(tok.vocab)} entries, e.g. vocab.get(65) = {tok.vocab.get(65)!r} (expected b'A'). "
            f""
        )

    def test_vocab_values_are_bytes(self):
        tok = BPE()()
        v = tok.vocab.get(104)
        assert isinstance(v, bytes), (
            f"vocab values must be bytes objects; vocab[104] is {v!r} of type {type(v).__name__}. "
            f""
        )

    def test_decode_ascii_and_multibyte(self):
        tok = BPE()()
        assert tok.decode([104, 105]) == "hi", f"decode([104, 105]) observed {tok.decode([104, 105])!r}, expected 'hi'"
        s = "héllo 🙂"
        ids = list(s.encode("utf-8"))  # é is 2 bytes, 🙂 is 4 bytes
        out = tok.decode(ids)
        assert out == s, (
            f"decode of the UTF-8 bytes of {s!r} ({ids}) observed {out!r}. Join ALL the bytes first, then "
            f"decode once."
        )
        assert tok.decode([]) == "", "decode([]) should be ''"

    def test_decode_invalid_utf8_uses_replacement_character(self):
        tok = BPE()()
        e = EDGE["decode_partial_utf8"]
        try:
            out1, out2 = tok.decode(e["ids"]), tok.decode(e["ids2"])
        except UnicodeDecodeError as err:
            pytest.fail(
                f"decode({e['ids']}) raised UnicodeDecodeError ({err}). Byte 195 alone is an incomplete "
                f"UTF-8 sequence; notebook §6 'Decoding' says what to do."
            )
        assert out1 == e["text"], f"decode({e['ids']}): expected {e['text']!r}, observed {out1!r}"
        assert out2 == e["text2"], f"decode({e['ids2']}): expected {e['text2']!r}, observed {out2!r}"


# ── Task 4: train ─────────────────────────────────────────────────────────────


class TestTrain:
    def test_wikipedia_example(self):
        tok = trained(WIKI["text"], WIKI["vocab_size"])
        expected = {(97, 97): 256, (256, 97): 257, (257, 98): 258}
        assert tok.merges == expected and list(tok.merges) == list(expected), (
            f"train('aaabdaaabac', 259): expected merges {expected} (in that order), observed {tok.merges}. "
            f"notebook §7 works this example by hand."
        )
        for k, hexval in WIKI["vocab_new_hex"].items():
            assert tok.vocab[int(k)] == bytes.fromhex(hexval), (
                f"vocab[{k}] should be {bytes.fromhex(hexval)!r}, observed {tok.vocab.get(int(k))!r}"
            )

    def test_exact_number_of_merges_and_ids(self):
        text = load_tinyshakespeare()[:3000]
        tok = trained(text, 300)
        assert len(tok.merges) == 44, (
            f"train(text, 300) must do exactly 300 - 256 = 44 merges, observed {len(tok.merges)}. "
            f""
        )
        assert list(tok.merges.values()) == list(range(256, 300)), (
            f"new ids must be 256, 257, ... in merge order; observed {list(tok.merges.values())[:6]}..."
        )
        assert len(tok.vocab) == 300, f"len(vocab) should be 300 after train(text, 300), observed {len(tok.vocab)}"
        tok0 = trained(text, 256)
        assert tok0.merges == {} and len(tok0.vocab) == 256, (
            f"train(text, 256) means zero merges; observed {len(tok0.merges)} merges, {len(tok0.vocab)} vocab entries"
        )

    def test_merge_keys_are_int_tuples(self):
        tok = trained(WIKI["text"], WIKI["vocab_size"])
        for pair, idx in tok.merges.items():
            assert isinstance(pair, tuple) and len(pair) == 2 and all(isinstance(x, int) for x in pair), (
                f"merges keys must be (int, int) tuples, observed key {pair!r} of type {type(pair).__name__}. "
                f""
            )
            assert isinstance(idx, int), f"merges values must be int ids, observed {idx!r}"

    def test_counting_includes_overlaps(self):
        e = EDGE["overlap_count"]
        tok = trained(e["text"], e["vocab_size"])
        assert list(tok.merges) == as_pairs(e["merges"]), (
            f"train({e['text']!r}, 257): expected first merge {as_pairs(e['merges'])} ((a, a) counted 3 times, "
            f"overlaps included, beats (b, c) counted 2), observed {list(tok.merges)}. Counting uses "
            f"get_stats on every neighboring position."
        )

    def test_tie_break_is_first_appearance(self):
        e = EDGE["tie_first_occurrence"]
        tok = trained(e["text"], e["vocab_size"])
        assert list(tok.merges) == as_pairs(e["merges"]), (
            f"train({e['text']!r}, 257): (99, 100)='cd' and (97, 98)='ab' both occur twice; the tie goes to "
            f"the pair that appears first, so expected {as_pairs(e['merges'])}, observed {list(tok.merges)}. "
            f""
        )

    def test_shakespeare_merges_match_minbpe_in_order(self):
        tok = shakespeare_tok()
        observed = list(tok.merges)
        expected = as_pairs(SHAKES["merges"])
        if observed != expected:
            pytest.fail(
                f"Merges learned from the first 20,000 characters of tiny Shakespeare with vocab_size 512 "
                f"differ from minbpe's. {first_mismatch(observed, expected)}. One wrong early choice changes "
                f"every later merge, so the first difference is what matters. A wrong tie-break (181 of these "
                f"256 rounds have a tie), overlap-less counting, or a non-left-to-right merge all show up here; "
                f"make TestGetStats, TestMerge and test_wikipedia_example pass first."
            )

    def test_shakespeare_vocab_bytes(self):
        tok = shakespeare_tok()
        expected = {int(k): bytes.fromhex(v) for k, v in SHAKES["vocab_hex"].items()}
        assert len(tok.vocab) == 512, f"len(vocab) should be 512, observed {len(tok.vocab)}"
        wrong = [i for i in expected if tok.vocab.get(i) != expected[i]]
        assert not wrong, (
            f"{len(wrong)} vocab entries differ; first: vocab[{wrong[0]}] observed {tok.vocab.get(wrong[0])!r}, "
            f"expected {expected[wrong[0]]!r}."
        )

    def test_vocab_consistent_with_merges(self):
        tok = shakespeare_tok()
        for (a, b), idx in tok.merges.items():
            assert tok.vocab[idx] == tok.vocab[a] + tok.vocab[b], (
                f"for merge ({a}, {b}) -> {idx}, vocab[{idx}] should equal vocab[{a}] + vocab[{b}] = "
                f"{tok.vocab[a] + tok.vocab[b]!r}, observed {tok.vocab[idx]!r}"
            )

    def test_deterministic_and_retraining_replaces(self):
        text = load_tinyshakespeare()[5000:8000]
        a, b = trained(text, 280), trained(text, 280)
        assert list(a.merges.items()) == list(b.merges.items()), (
            f"two trainings on the same text gave different merges ({first_mismatch(list(a.merges), list(b.merges))}). "
            f"Training must be deterministic."
        )
        a.train(text, 260)
        assert len(a.merges) == 4 and len(a.vocab) == 260, (
            f"training an already-trained tokenizer again with vocab_size 260 should REPLACE its merges "
            f"(4 merges, 260 vocab entries); observed {len(a.merges)} merges, {len(a.vocab)} vocab entries. "
            f""
        )

    def test_verbose_flag_accepted(self, capsys):
        tok = BPE()()
        tok.train(WIKI["text"], WIKI["vocab_size"], verbose=True)
        assert list(tok.merges) == as_pairs(WIKI["merges"]), "verbose=True must not change what is learned"
        assert capsys.readouterr().out.strip(), "verbose=True should print something (one line per merge)"


# ── Task 5: encode ────────────────────────────────────────────────────────────


class TestEncode:
    def test_untrained_encode_is_raw_bytes(self):
        tok = BPE()()
        out = tok.encode("hé")
        assert out == [104, 195, 169], (
            f"an untrained tokenizer's encode('hé') should be the UTF-8 bytes [104, 195, 169], observed {out}. "
            f""
        )
        assert tok.encode("") == [], f"encode('') should be [], observed {tok.encode('')}"
        assert tok.encode("x") == [120], f"encode('x') should be [120], observed {tok.encode('x')}"

    def test_returns_list_of_ints(self):
        tok = trained(WIKI["text"], WIKI["vocab_size"])
        out = tok.encode("abc")
        assert isinstance(out, list) and all(isinstance(i, int) for i in out), (
            f"encode must return a list of Python ints, observed {out!r}"
        )

    def test_wikipedia_example(self):
        tok = trained(WIKI["text"], WIKI["vocab_size"])
        out = tok.encode(WIKI["text"])
        assert out == WIKI["encoded"], (
            f"encode('aaabdaaabac') after train(…, 259): expected {WIKI['encoded']}, observed {out}. "
            f""
        )

    def test_merge_scans_left_to_right(self):
        e = EDGE["encode_left_to_right"]
        tok = trained(e["train_text"], e["vocab_size"])
        out = tok.encode(e["text"])
        assert out == e["ids"], (
            f"with the single merge (97, 97) -> 256, encode({e['text']!r}) should be {e['ids']}, observed {out}. "
            f""
        )

    def test_lowest_rank_first_not_leftmost(self):
        e = EDGE["encode_rank_order"]
        tok = trained(e["train_text"], e["vocab_size"])
        assert list(tok.merges) == as_pairs(e["merges"]), f"setup: expected merges {e['merges']}, observed {list(tok.merges)}"
        out = tok.encode(e["text"])
        assert out == e["ids"], (
            f"merges are (98, 99)='bc' -> 256 (rank 0), (256, 256) -> 257, (97, 98)='ab' -> 258. In 'abc' both "
            f"'ab' and 'bc' are mergeable; the LOWER id wins, so expected {e['ids']}, observed {out}. "
            f""
        )

    def test_shakespeare_fixed_strings(self):
        tok = shakespeare_tok()
        for case in SHAKES["encodings"]:
            out = tok.encode(case["text"])
            assert out == case["ids"], (
                f"encode({case['text']!r}) with the Shakespeare tokenizer differs from minbpe: "
                f"{first_mismatch(out, case['ids'])}. If TestTrain passes, the encode loop is the suspect. "
                f""
            )

    def test_unicode_training_and_encoding(self):
        tok = trained(UNI["train_text"], UNI["vocab_size"])
        assert list(tok.merges) == as_pairs(UNI["merges"]), (
            f"merges learned from the unicode paragraph differ from minbpe: "
            f"{first_mismatch(list(tok.merges), as_pairs(UNI['merges']))}. Train on the UTF-8 bytes, not on "
            f"characters."
        )
        for case in UNI["encodings"]:
            out = tok.encode(case["text"])
            assert out == case["ids"], f"encode({case['text']!r}): {first_mismatch(out, case['ids'])}"
            assert tok.decode(out) == case["text"], f"round trip failed for {case['text']!r}"

    def test_characters_never_seen_in_training(self):
        tok = shakespeare_tok()  # trained on plain English ASCII
        for case in UNI["shakespeare_tokenizer_encodings"]:
            out = tok.encode(case["text"])
            assert out == case["ids"], (
                f"encode({case['text']!r}) with the Shakespeare tokenizer: {first_mismatch(out, case['ids'])}. "
                f"Bytes never seen in training simply stay as ids 0..255."
            )

    def test_round_trip(self):
        tok = shakespeare_tok()
        later = load_tinyshakespeare()[100_000:102_000]  # text the tokenizer never saw
        strings = [
            "", "a", "  ", "\n\n\n", "hello world", "ÇĞİÖŞÜ çğıöşü", "naïve café crème brûlée",
            "🙂🚀✨ emoji", "日本語のテキスト", "tab\there\x00nul", "e e e e e e e e", later,
        ]
        for s in strings:
            out = tok.decode(tok.encode(s))
            assert out == s, (
                f"decode(encode(s)) != s for s = {s[:60]!r}{'...' if len(s) > 60 else ''}; "
                f"got {out[:60]!r}."
            )

    def test_never_more_tokens_than_bytes(self):
        tok = shakespeare_tok()
        for s in ["KING RICHARD III:", "zzzz qqqq", "Günaydın 🙂", "x" * 50, load_tinyshakespeare()[50_000:51_000]]:
            n_ids, n_bytes = len(tok.encode(s)), len(s.encode("utf-8"))
            assert n_ids <= n_bytes, (
                f"encode produced {n_ids} tokens for a string of {n_bytes} UTF-8 bytes ({s[:30]!r}); each merge "
                f"can only shorten the list."
            )
            if s.isascii():
                assert n_ids <= len(s), f"ASCII string of {len(s)} characters gave {n_ids} tokens"

    def test_compression_ratio_on_training_text(self):
        tok = shakespeare_tok()
        text = _CACHE["text"]
        ids = tok.encode(text)
        ratio = len(text.encode("utf-8")) / len(ids)
        assert len(ids) == SHAKES["train_text_num_tokens"], (
            f"encoding the 20,000-character training text should give {SHAKES['train_text_num_tokens']} tokens "
            f"(minbpe), observed {len(ids)} (compression ratio {ratio:.4f}, expected "
            f"{SHAKES['compression_ratio']:.4f})."
        )
        assert ratio > 1.5


# ── Task 6: save and load ─────────────────────────────────────────────────────


class TestSaveLoad:
    def test_save_writes_json_with_merges_in_order(self, tmp_path):
        tok = trained(WIKI["text"], WIKI["vocab_size"])
        path = tmp_path / "wiki_tok.json"
        tok.save(str(path))
        assert path.exists(), (
            f"save({str(path)!r}) should create exactly that file; found {sorted(p.name for p in tmp_path.iterdir())}. "
            f""
        )
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except json.JSONDecodeError as err:
            pytest.fail(f"the saved file is not valid JSON ({err}).")
        assert isinstance(data, dict) and "merges" in data, f"the JSON must be an object with a 'merges' key, observed {data!r}"
        assert data["merges"] == WIKI["merges"], (
            f"data['merges'] should be {WIKI['merges']} (pairs as lists, in merge order), observed {data['merges']}"
        )

    def test_load_handwritten_file(self, tmp_path):
        path = tmp_path / "hand.json"
        path.write_text(json.dumps({"merges": [[97, 97], [256, 97], [257, 98]]}), encoding="utf-8")
        cls = BPE()
        tok = cls.load(path)
        assert isinstance(tok, cls), f"BPETokenizer.load(path) must return a BPETokenizer, observed {type(tok).__name__}"
        assert tok.merges == {(97, 97): 256, (256, 97): 257, (257, 98): 258}, (
            f"loaded merges observed {tok.merges}. Element k of the list becomes id 256 + k, and keys must "
            f"be tuples (JSON gives lists)."
        )
        assert tok.vocab.get(258) == b"aaab", f"loaded vocab[258] should be b'aaab', observed {tok.vocab.get(258)!r}"
        assert tok.encode("aaabdaaabac") == WIKI["encoded"]

    def test_save_load_round_trip(self, tmp_path):
        tok = shakespeare_tok()
        path = tmp_path / "shakes.json"
        tok.save(path)
        tok2 = BPE().load(str(path))
        assert list(tok2.merges.items()) == list(tok.merges.items()), (
            f"merges after save -> load differ: {first_mismatch(list(tok2.merges.items()), list(tok.merges.items()))}. "
            f""
        )
        assert tok2.vocab == tok.vocab, "vocab after save -> load differs from the original"
        for case in SHAKES["encodings"]:
            assert tok2.encode(case["text"]) == tok.encode(case["text"]), f"encode differs after load for {case['text']!r}"

    def test_loaded_tokenizer_is_independent(self, tmp_path):
        tok = trained(WIKI["text"], WIKI["vocab_size"])
        path = tmp_path / "a.json"
        tok.save(path)
        cls = BPE()
        t1, t2 = cls.load(path), cls.load(path)
        t1.merges[(1, 2)] = 999
        assert (1, 2) not in t2.merges and (1, 2) not in cls().merges, (
            "two loaded tokenizers (or a new BPETokenizer()) share the same merges dict; each tokenizer needs "
            f"its own dicts, created per object."
        )
