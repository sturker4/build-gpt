"""Module 06 tests for mygpt/tokenizer/gpt2.py (bytes_to_unicode, pretokenize, GPT2Tokenizer).

Where the expected values come from:
- Small examples (byte-table entries, regex chunks, the toy vocabularies) are worked by
  hand in notebook §4, §6 and §11, and in the comments next to each test.
- tests/fixtures/tiktoken_gpt2_cases.json holds the ids produced by tiktoken's "gpt2"
  encoding (version in tests/fixtures/PROVENANCE.md) for 61 strings, cross-checked
  against OpenAI's original GPT-2 encoder.py. tests/fixtures/byte_table.json is OpenAI's
  byte-to-unicode table, cross-checked against tiktoken and encoder.json.

Tests that need GPT-2's two asset files (about 1.5 MB) download them once into
~/.cache/mygpt/gpt2/ through mygpt_support.assets; later runs are offline. If the files
are not cached and there is no network, those tests are SKIPPED with a message.

Failure messages say what was compared and what was observed. They never say how to fix the code.
"""

from __future__ import annotations

import ast
import inspect
import json
import random
import sys
from pathlib import Path

import pytest

from mygpt_support.assets import (
    GPT2_TOKENIZER_FILES,
    AssetDownloadError,
    _sha256,
    get_gpt2_tokenizer_assets,
)
from mygpt_support.data import load_tinyshakespeare
from mygpt_support.testing import learner_attr

FIXTURES = Path(__file__).resolve().parent / "fixtures"
MOD = "mygpt.tokenizer.gpt2"
EOT = "<|endoftext|>"

GOLD = json.loads((FIXTURES / "tiktoken_gpt2_cases.json").read_text(encoding="utf-8"))
CASES = GOLD["cases"]
PARTIAL = GOLD["partial_decode"]
BYTE_TABLE = json.loads((FIXTURES / "byte_table.json").read_text(encoding="utf-8"))["codepoints"]


def _case_id(c: dict) -> str:
    t = c["text"]
    return repr(t if len(t) <= 24 else t[:21] + "...")


def bytes_to_unicode():
    return learner_attr(MOD, "bytes_to_unicode", "M06")()


def pretokenize(text):
    return learner_attr(MOD, "pretokenize", "M06")(text)


def Tok():
    return learner_attr(MOD, "GPT2Tokenizer", "M06")


_CACHE: dict = {}


def gpt2_assets() -> tuple[Path, Path]:
    """Return the cached asset paths, downloading once; skip the calling test if impossible."""
    if "skip" in _CACHE:  # tried once already in this session: do not retry for every test
        pytest.skip(_CACHE["skip"])
    if "paths" not in _CACHE:
        try:
            _CACHE["paths"] = get_gpt2_tokenizer_assets()
        except AssetDownloadError as e:
            _CACHE["skip"] = (
                f"GPT-2 tokenizer assets are not cached and could not be downloaded: {e} "
                "Connect to the internet once and re-run (notebook §12)."
            )
            pytest.skip(_CACHE["skip"])
    return _CACHE["paths"]


def gpt2_tok():
    """Load the learner's GPT2Tokenizer.from_pretrained() once and reuse it.

    Called inside test bodies (not as a pytest fixture) so that a missing name shows up
    as a test FAILURE with NotImplementedError rather than a setup error.

    If from_pretrained() crashes, the first test that calls it shows the full traceback;
    every later test fails with one short line instead of repeating it ~190 times.
    """
    gpt2_assets()
    if "tok_error" in _CACHE:
        pytest.fail(
            f"from_pretrained() failed earlier: {_CACHE['tok_error']}; "
            "fix TestFromPretrained first (-k TestFromPretrained -x).",
            pytrace=False,
        )
    if "tok" not in _CACHE:
        try:
            _CACHE["tok"] = Tok().from_pretrained()
        except NotImplementedError:
            raise  # skeleton: keep the "not written yet" message on every test
        except Exception as e:
            first_line = (str(e).splitlines() or [""])[0][:200]
            _CACHE["tok_error"] = f"{type(e).__name__}: {first_line}"
            raise
    return _CACHE["tok"]


def _show(tok, i) -> str:
    try:
        return repr(tok.decoder[i])
    except Exception:
        return "?"


def first_mismatch(tok, observed: list, expected: list) -> str:
    for i, (o, e) in enumerate(zip(observed, expected)):
        if o != e:
            return (
                f"first difference at position {i}: observed id {o} (token {_show(tok, o)}), "
                f"expected id {e} (token {_show(tok, e)})"
            )
    if len(observed) != len(expected):
        return f"lengths differ: observed {len(observed)} ids, expected {len(expected)}"
    return "no difference"


# ── Rule enforcement ──────────────────────────────────────────────────────────

ALLOWED_TOP_LEVEL = {"regex", "mygpt", "mygpt_support"}
FORBIDDEN = {"tiktoken", "transformers", "tokenizers", "sentencepiece", "minbpe"}


def test_only_allowed_imports():
    """The point of the module is to reproduce GPT-2's tokenizer yourself."""
    mod = __import__(MOD, fromlist=["_"])
    tree = ast.parse(inspect.getsource(mod))
    imported = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported |= {a.name.split(".")[0] for a in node.names}
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
            imported.add(node.module.split(".")[0])
    bad = sorted(m for m in imported if m in FORBIDDEN or (m not in sys.stdlib_module_names and m not in ALLOWED_TOP_LEVEL))
    assert not bad, (
        f"mygpt/tokenizer/gpt2.py imports {bad}. Module 06 allows the standard library, `regex`, "
        "`mygpt` (your own Module 05 code) and `mygpt_support` only (notebook §11 'Allowed')."
    )


# ── Task 1: bytes_to_unicode ──────────────────────────────────────────────────


class TestBytesToUnicode:
    def test_shape_of_table(self):
        t = bytes_to_unicode()
        assert isinstance(t, dict), f"bytes_to_unicode() must return a dict, observed {type(t).__name__}"
        assert sorted(t) == list(range(256)), (
            f"keys must be exactly the integers 0..255; observed {len(t)} keys "
            f"(min {min(t) if t else None}, max {max(t) if t else None})."
        )
        bad = [b for b, c in t.items() if not (isinstance(c, str) and len(c) == 1)]
        assert not bad, f"every value must be a 1-character str; bytes {bad[:5]} are not."
        assert len(set(t.values())) == 256, (
            f"the 256 values must be distinct (otherwise decoding is ambiguous); observed {len(set(t.values()))} "
            f"distinct values."
        )

    def test_hand_values(self):
        t = bytes_to_unicode()
        # printable bytes map to themselves; the rest are shifted to 256, 257, ... in byte order
        expected = {
            ord("!"): "!", ord("A"): "A", ord("~"): "~",   # 33..126 kept
            161: "¡", 172: "¬", 174: "®", 255: "ÿ",          # 161..172 and 174..255 kept
            0: chr(256),        # first non-printable byte -> first shifted character "Ā"
            9: chr(256 + 9),    # tab: bytes 0..32 are all shifted, so byte b <= 32 -> 256 + b
            10: chr(266),       # newline "Ċ"
            32: chr(288),       # space "Ġ"
            127: chr(256 + 33), # DEL: 33 shifted bytes (0..32) come before it
            173: chr(323),      # soft hyphen, the last (68th) shifted byte -> 256 + 67
        }
        wrong = {b: (t.get(b), c) for b, c in expected.items() if t.get(b) != c}
        assert not wrong, (
            "byte -> (observed, expected) for the entries that differ:\n  "
            + "\n  ".join(f"{b}: {o!r} vs {e!r}" for b, (o, e) in wrong.items())
            + f"\nSee notebook §4 'The byte-to-unicode table'."
        )
        assert t[32] == "Ġ", "the space byte must be 'Ġ' (chr 288)"

    def test_188_printable_bytes_map_to_themselves(self):
        t = bytes_to_unicode()
        same = [b for b in range(256) if t[b] == chr(b)]
        shifted = [b for b in range(256) if t[b] != chr(b)]
        assert len(same) == 188, (
            f"expected 188 bytes to map to chr(b) themselves, observed {len(same)}."
        )
        assert [ord(t[b]) for b in shifted] == list(range(256, 256 + 68)), (
            "the 68 other bytes, in increasing byte order, must map to chr(256), chr(257), ..., chr(323); "
            f"observed code points {[ord(t[b]) for b in shifted][:8]}..."
        )

    def test_full_table_matches_openai(self):
        t = bytes_to_unicode()
        diffs = [(b, ord(t[b]), BYTE_TABLE[b]) for b in range(256) if ord(t[b]) != BYTE_TABLE[b]]
        assert not diffs, (
            f"{len(diffs)} entries differ from OpenAI's table (byte, observed code point, expected): {diffs[:6]}. "
            f""
        )


# ── Task 2: pretokenize ───────────────────────────────────────────────────────

CHUNK_EXAMPLES = [
    # the space belongs to the FOLLOWING word: " world", not "hello "
    ("hello world", ["hello", " world"]),
    # contractions are their own alternatives and are tried first; " I" takes its space
    ("don't I'll", ["don", "'t", " I", "'ll"]),
    # \s+(?!\S) takes a whitespace run but leaves its last space for the next word
    ("a   b", ["a", "  ", " b"]),
    # same rule with a newline: "\n\n " is whitespace not followed by non-space; " y" keeps one space
    ("x\n\n  y", ["x", "\n\n ", " y"]),
    # digits are \p{N}; "." is neither letter nor digit nor space, so it is a punctuation chunk
    ("12345 3.14", ["12345", " 3", ".", "14"]),
    # runs of punctuation stay together; the space before "what" goes with "what"
    ("Wait... what?!", ["Wait", "...", " what", "?!"]),
]


class TestPretokenize:
    @pytest.mark.parametrize("text,expected", CHUNK_EXAMPLES, ids=[repr(t) for t, _ in CHUNK_EXAMPLES])
    def test_hand_examples(self, text, expected):
        out = pretokenize(text)
        assert out == expected, (
            f"pretokenize({text!r}):\n  expected {expected}\n  observed {out}\n"
            f"Check the pattern string character by character against notebook §5."
        )

    def test_quirks(self):
        # the contraction alternatives are lowercase only, so "'T" is NOT a contraction chunk
        out = pretokenize("DON'T")
        assert out == ["DON", "'", "T"], (
            f"pretokenize(\"DON'T\"): expected ['DON', \"'\", 'T'] (contractions are lowercase only), observed {out}"
        )
        # whitespace at the very end: nothing follows, so the whole run is one chunk
        assert pretokenize("trailing   ") == ["trailing", "   "], f"observed {pretokenize('trailing   ')}"
        assert pretokenize("") == [], f"pretokenize('') should be [], observed {pretokenize('')}"
        # non-ASCII letters are \p{L}; the emoji is neither letter nor digit
        out = pretokenize("Günaydın naïve 日本語 🙂")
        assert out == ["Günaydın", " naïve", " 日本語", " 🙂"], (
            f"unicode letters must stay inside word chunks (\\p{{L}}); observed {out}."
        )

    def test_chunks_join_back_to_text(self):
        for c in CASES:
            out = pretokenize(c["text"])
            assert "".join(out) == c["text"], (
                f"joining the chunks of {c['text']!r} gave {''.join(out)!r}; chunks must cover the text exactly"
            )
            assert out == c["chunks"], f"pretokenize({c['text']!r}): expected {c['chunks']}, observed {out}"


# ── Task 3: constructor and chunk-level BPE on toy vocabularies ───────────────
#
# Toy vocabularies are written directly in the byte-to-unicode alphabet. Plain ASCII
# letters stand for themselves, "Ġ" is the space byte, and "Ã" "©" are the two bytes
# of "é" (0xC3 = 195 and 0xA9 = 169, both printable, so they stand for themselves).


def toy(encoder: dict[str, int], merges: list[tuple[str, str]]):
    return Tok()(encoder, merges)


class TestChunkBPE:
    def test_constructor_tables(self):
        t = toy({"a": 0, "b": 1, "c": 2, "bc": 3, "ab": 4}, [("b", "c"), ("a", "b")])
        assert t.bpe_ranks == {("b", "c"): 0, ("a", "b"): 1}, (
            f"bpe_ranks must map each merge pair (a tuple of two str) to its position in the merges list; "
            f"observed {t.bpe_ranks}."
        )
        assert t.decoder == {0: "a", 1: "b", 2: "c", 3: "bc", 4: "ab"}, f"decoder must invert encoder; observed {t.decoder}"
        assert t.encoder["bc"] == 3
        assert type(t).n_vocab == 50257 and type(t).eot_token == 50256, "class attributes n_vocab=50257, eot_token=50256"

    def test_lowest_rank_first_not_leftmost(self):
        # "abc": present pairs (a,b) rank 1 and (b,c) rank 0 -> merge (b,c) first -> a | bc -> no rank left
        t = toy({"a": 0, "b": 1, "c": 2, "bc": 3, "ab": 4}, [("b", "c"), ("a", "b")])
        out = t.encode_ordinary("abc")
        assert out == [0, 3], (
            f"toy encode_ordinary('abc') with ranks (b,c)=0, (a,b)=1: expected [0, 3] (a, bc), observed {out}. "
            f"[4, 2] means you merged the leftmost pair instead of the lowest rank."
        )

    def test_keeps_merging_until_no_rank(self):
        # "abc": (a,b) rank 0 -> ab c; then (ab,c) rank 1 -> abc
        t = toy({"a": 0, "b": 1, "c": 2, "ab": 3, "abc": 4}, [("a", "b"), ("ab", "c")])
        out = t.encode_ordinary("abc")
        assert out == [4], f"toy encode_ordinary('abc'): expected [4] ('abc' after two merges), observed {out}"
        out2 = t.encode_ordinary("cab")
        assert out2 == [2, 3], f"toy encode_ordinary('cab'): expected [2, 3] (c, ab), observed {out2}"

    def test_merges_never_cross_chunks(self):
        # "ab ab" -> chunks "ab" and " ab" (bytes a b | Ġ a b).
        # Rank 0 is (b, Ġ): it would apply ACROSS the chunk boundary if the text were one list.
        # Chunk "ab": (a,b) rank 1 -> [ab].  Chunk "Ġab": (Ġ,a) rank 2 vs (a,b) rank 1 -> Ġ ab -> stop.
        enc = {"a": 0, "b": 1, "Ġ": 2, "ab": 3, "bĠ": 4, "Ġa": 5}
        t = toy(enc, [("b", "Ġ"), ("a", "b"), ("Ġ", "a")])
        out = t.encode_ordinary("ab ab")
        assert out == [3, 2, 3], (
            f"toy encode_ordinary('ab ab'): expected [3, 2, 3] (ab | Ġ ab), observed {out}. "
            f"[0, 4, 3] means a merge crossed the chunk boundary between 'ab' and ' ab'."
        )

    def test_space_and_multibyte(self):
        enc = {"a": 0, "Ġ": 1, "Ġa": 2, "Ã": 3, "©": 4, "Ã©": 5}
        t = toy(enc, [("Ġ", "a"), ("Ã", "©")])
        out = t.encode_ordinary(" a")
        assert out == [2], f"toy encode_ordinary(' a'): the space byte is 'Ġ', so expected [2] ('Ġa'), observed {out}"
        out = t.encode_ordinary("é")
        assert out == [5], (
            f"toy encode_ordinary('é'): 'é' is bytes 195, 169 -> 'Ã' '©' -> merged 'Ã©' -> expected [5], observed {out}. "
            f"Start from the UTF-8 BYTES, mapped through bytes_to_unicode."
        )
        assert t.encode_ordinary("") == [], "encode_ordinary('') should be []"


# ── Task 4: from_pretrained ───────────────────────────────────────────────────


class TestFromPretrained:
    def test_sizes(self):
        tok = gpt2_tok()
        assert len(tok.encoder) == 50257, (
            f"len(encoder): expected 50257 (50,000 merges + 256 bytes + <|endoftext|>), observed {len(tok.encoder)}"
        )
        assert len(tok.bpe_ranks) == 50000, (
            f"len(bpe_ranks): expected 50000, observed {len(tok.bpe_ranks)}. 50001 usually means the "
            f"'#version' header or the empty last line was kept as a merge."
        )
        assert tok.n_vocab == 50257 and tok.eot_token == 50256

    def test_first_and_last_merge(self):
        tok = gpt2_tok()
        keys = list(tok.bpe_ranks)
        assert all(isinstance(k, tuple) and len(k) == 2 and all(isinstance(s, str) for s in k) for k in keys[:10]), (
            f"bpe_ranks keys must be (str, str) tuples, e.g. ('Ġ', 't'); observed {keys[:3]}. "
            f"(Checked first: with the wrong key type every rank lookup below returns None.)"
        )
        assert tok.bpe_ranks.get(("Ġ", "t")) == 0, (
            f"the first merge line after the header is 'Ġ t' and must have rank 0; observed rank "
            f"{tok.bpe_ranks.get(('Ġ', 't'))}. Off by one means the header was counted."
        )
        assert tok.bpe_ranks.get(("Ġg", "azed")) == 49999, (
            f"the last line 'Ġg azed' must have rank 49999; observed {tok.bpe_ranks.get(('Ġg', 'azed'))}"
        )

    def test_encoder_entries(self):
        tok = gpt2_tok()
        assert tok.encoder[EOT] == 50256 and tok.decoder[50256] == EOT
        assert tok.encoder["Ġ"] == 220 and tok.encoder["!"] == 0, "encoder['Ġ'] should be 220 and encoder['!'] 0"
        assert tok.decoder[995] == "Ġworld", f"decoder[995]: expected 'Ġworld', observed {tok.decoder.get(995)!r}"

    def test_assets_dir_argument(self):
        enc_path, _ = gpt2_assets()
        tok = Tok().from_pretrained(assets_dir=enc_path.parent)
        assert len(tok.encoder) == 50257 and len(tok.bpe_ranks) == 50000, (
            f"from_pretrained(assets_dir=<folder with the two files>) must read that folder."
        )


# ── Task 5: encode_ordinary against tiktoken ──────────────────────────────────


class TestEncodeOrdinary:
    def test_hello_world(self):
        tok = gpt2_tok()
        out = tok.encode_ordinary("hello world")
        assert out == [31373, 995], (
            f"encode_ordinary('hello world'): expected [31373, 995] ('hello', 'Ġworld'), observed {out}. "
            f"{first_mismatch(tok, out, [31373, 995])}."
        )

    @pytest.mark.parametrize("case", CASES, ids=[_case_id(c) for c in CASES])
    def test_matches_tiktoken(self, case):
        tok = gpt2_tok()
        out = tok.encode_ordinary(case["text"])
        exp = case["encode_ordinary"]
        assert out == exp, (
            f"encode_ordinary({case['text']!r}) differs from tiktoken gpt2.\n"
            f"  {first_mismatch(tok, out, exp)}\n  chunks: {case['chunks']}\n"
            f""
        )

    def test_never_emits_eot(self):
        tok = gpt2_tok()
        for c in CASES:
            out = tok.encode_ordinary(c["text"])
            assert 50256 not in out, f"encode_ordinary({c['text']!r}) produced id 50256; it must never emit special tokens"
        out = tok.encode_ordinary(EOT)
        assert out == [27, 91, 437, 1659, 5239, 91, 29], (
            f"encode_ordinary('<|endoftext|>') must treat it as plain text: expected "
            f"[27, 91, 437, 1659, 5239, 91, 29] ('<', '|', 'end', 'of', 'text', '|', '>'), observed {out}"
        )


# ── Task 6: encode with special tokens ────────────────────────────────────────


class TestEncodeSpecial:
    def test_allowed_eot_alone(self):
        tok = gpt2_tok()
        out = tok.encode(EOT, allowed_special={EOT})
        assert out == [50256], f"encode('<|endoftext|>', allowed_special={{'<|endoftext|>'}}): expected [50256], observed {out}"
        out = tok.encode(EOT, allowed_special=frozenset({EOT}))
        assert out == [50256], "allowed_special may also be a frozenset"

    @pytest.mark.parametrize("case", CASES, ids=[_case_id(c) for c in CASES])
    def test_matches_tiktoken_allowed(self, case):
        tok = gpt2_tok()
        out = tok.encode(case["text"], allowed_special={EOT})
        exp = case["encode_allowed_eot"]
        assert out == exp, (
            f"encode({case['text']!r}, allowed_special={{'<|endoftext|>'}}) differs from tiktoken.\n"
            f"  {first_mismatch(tok, out, exp)}\n"
        )

    def test_disallowed_raises(self):
        tok = gpt2_tok()
        for c in CASES:
            if c["encode_default_raises"]:
                with pytest.raises(ValueError):
                    tok.encode(c["text"])
                    pytest.fail(f"encode({c['text']!r}) with no allowed_special must raise ValueError.")

    def test_default_equals_ordinary_without_specials(self):
        tok = gpt2_tok()
        for c in CASES:
            if not c["encode_default_raises"]:
                out = tok.encode(c["text"])
                assert out == c["encode_ordinary"], (
                    f"encode({c['text']!r}) on text without special tokens must equal encode_ordinary; "
                    f"{first_mismatch(tok, out, c['encode_ordinary'])}"
                )


# ── Task 7: decode ────────────────────────────────────────────────────────────


class TestDecode:
    def test_hello_world(self):
        tok = gpt2_tok()
        assert tok.decode([31373, 995]) == "hello world", f"decode([31373, 995]) observed {tok.decode([31373, 995])!r}"
        assert tok.decode([]) == "", "decode([]) should be ''"
        assert tok.decode([50256]) == EOT, f"decode([50256]) should be '<|endoftext|>', observed {tok.decode([50256])!r}"

    @pytest.mark.parametrize("case", CASES, ids=[_case_id(c) for c in CASES])
    def test_round_trip(self, case):
        tok = gpt2_tok()
        for key in ("encode_ordinary", "encode_allowed_eot"):
            out = tok.decode(case[key])
            assert out == case["text"], (
                f"decode of tiktoken's ids for {case['text']!r} gave {out!r}. Bytes must come from the INVERSE "
                f"byte-to-unicode table, one byte per character."
            )

    def test_partial_multibyte_uses_replacement(self):
        tok = gpt2_tok()
        for p in PARTIAL:
            out = tok.decode(p["ids"])
            assert out == p["decoded"], (
                f"decode({p['ids']}) (a prefix of the ids of {p['source_text']!r}): expected {p['decoded']!r}, "
                f"observed {out!r}. Use errors='replace' after joining ALL bytes."
            )

    def test_toy_decode(self):
        enc = {"a": 0, "Ġ": 1, "Ġa": 2, "Ã": 3, "©": 4, "Ã©": 5}
        t = toy(enc, [("Ġ", "a"), ("Ã", "©")])
        assert t.decode([2, 5]) == " aé", f"toy decode([2, 5]) ('Ġa', 'Ã©'): expected ' aé', observed {t.decode([2, 5])!r}"
        assert t.decode([3]) == "�", (
            f"toy decode([3]) is the lone byte 195 (half of 'é'): expected '\\ufffd', observed {t.decode([3])!r}. "
            f""
        )


# ── Asset download (network) and slow agreement test ─────────────────────────


@pytest.mark.network
def test_fresh_download_verifies_hashes(tmp_path):
    """Downloads both files into an empty folder and checks size and SHA-256 (provided code)."""
    enc, bpe = get_gpt2_tokenizer_assets(tmp_path)
    for path in (enc, bpe):
        url, sha, size = GPT2_TOKENIZER_FILES[path.name]
        assert path.stat().st_size == size and _sha256(path) == sha, f"{path.name} size/hash mismatch"


@pytest.mark.slow
def test_agrees_with_tiktoken_on_shakespeare_lines():
    """2,000 random lines of tiny Shakespeare (seeded), compared with tiktoken built from the same files."""
    import tiktoken
    from tiktoken.load import data_gym_to_mergeable_bpe_ranks
    from tiktoken_ext.openai_public import r50k_pat_str

    enc_path, bpe_path = gpt2_assets()
    oracle = tiktoken.Encoding(
        name="gpt2_from_cached_files",
        pat_str=r50k_pat_str,
        mergeable_ranks=data_gym_to_mergeable_bpe_ranks(str(bpe_path), str(enc_path)),
        special_tokens={EOT: 50256},
    )
    tok = gpt2_tok()
    lines = load_tinyshakespeare().split("\n")
    sample = random.Random(1234).sample(lines, 2000)
    bad = []
    for line in sample:
        text = line + "\n"
        out, exp = tok.encode_ordinary(text), oracle.encode_ordinary(text)
        if out != exp:
            bad.append((text, first_mismatch(tok, out, exp)))
        elif tok.decode(out) != text:
            bad.append((text, "round trip failed"))
    assert not bad, f"{len(bad)} of 2000 lines disagree with tiktoken; first: {bad[0]}."
