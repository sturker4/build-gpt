"""Module 10 tests for mygpt/data/prepare.py (Tasks 1, 2, 3 and 8).

Where the expected values come from:
- The header bytes are written out by hand from the llm.c format definition (notebook §4):
  256 little-endian int32 values [20240520, 1, n_tokens, 0, ...], then uint16 tokens.
- tests/fixtures/shards/ holds tiny .bin files written privately with plain numpy from
  that same definition (not with any learner-style function); see PROVENANCE.md.
- tests/fixtures/tokenize_cases.json holds token ids from tiktoken's official "gpt2"
  encoding for 3 texts, with 50256 prepended.
- tests/fixtures/shakespeare_prepare.json holds the expected file names, token counts and
  SHA-256 fingerprints of the files `main` must write for tiny Shakespeare, computed
  privately from tiktoken's ids by applying the notebook §11 rules, and cross-checked against
  a reference run.

Tests that need a tokenizer use the PROVIDED TiktokenGPT2, so they do not depend on your
Module 06 code; one test compares with your GPT2Tokenizer if it exists. TiktokenGPT2 reads
GPT-2's two asset files (cached by Module 06); if they are not cached and there is no
network, those tests are SKIPPED.

Failure messages say what was compared and what was observed. They never say how to fix the code.
"""

from __future__ import annotations

import hashlib
import json
import re
import struct
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from mygpt_support.assets import AssetDownloadError
from mygpt_support.testing import learner_attr

MOD = "mygpt.data.prepare"
FIXTURES = Path(__file__).resolve().parent / "fixtures"
SHARDS = FIXTURES / "shards"
REPO_ROOT = Path(__file__).resolve().parents[3]


def attr(name):
    return learner_attr(MOD, name, "M10")


def header_bytes(magic=20240520, version=1, n=0):
    """The 1024 header bytes, written out by hand: 256 little-endian int32."""
    return struct.pack("<256i", magic, version, n, *([0] * 253))


_TOK: dict = {}


def tiktoken_tok():
    if "skip" in _TOK:
        pytest.skip(_TOK["skip"])
    if "tok" not in _TOK:
        from mygpt_support.tiktoken_backend import TiktokenGPT2

        try:
            _TOK["tok"] = TiktokenGPT2()
        except AssetDownloadError as e:
            _TOK["skip"] = f"GPT-2 tokenizer assets not cached and not downloadable: {e}"
            pytest.skip(_TOK["skip"])
    return _TOK["tok"]


# --------------------------------------------------------------------------- Task 1
class TestWriteDatafile:
    def test_constants(self):
        got = (attr("HEADER_INTS"), attr("MAGIC"), attr("VERSION"))
        assert got == (256, 20240520, 1), (
            f"(HEADER_INTS, MAGIC, VERSION): expected (256, 20240520, 1), observed {got}. notebook §4."
        )

    def test_header_and_token_bytes_exact(self, tmp_path):
        p = tmp_path / "a.bin"
        attr("write_datafile")(p, np.array([50256, 7, 0], dtype=np.int64))
        got = p.read_bytes()
        expected = header_bytes(n=3) + struct.pack("<3H", 50256, 7, 0)
        assert len(got) == len(expected), (
            f"file size: expected {len(expected)} bytes (1024 header + 3 tokens x 2 bytes), observed {len(got)}. "
            f"A 2048-byte header means int64 header values; 6 bytes per token means uint16 was not used for tokens "
            f"(observed tokens part {len(got) - 1024} bytes if the header is right)."
        )
        assert got[:1024] == expected[:1024], (
            f"header bytes differ. Expected int32 values [20240520, 1, 3, 0, ...]; observed first 4 int32 "
            f"{list(struct.unpack('<4i', got[:16]))}."
        )
        assert got[1024:] == expected[1024:], (
            f"token bytes differ: expected uint16 [50256, 7, 0], observed bytes {got[1024:]!r}."
        )

    @pytest.mark.parametrize("dtype", [np.int32, np.int64, np.uint16, np.uint32])
    def test_any_integer_dtype(self, tmp_path, dtype):
        p = tmp_path / "a.bin"
        attr("write_datafile")(p, np.array([65535, 1, 50256], dtype=dtype))
        expected = header_bytes(n=3) + struct.pack("<3H", 65535, 1, 50256)
        assert p.read_bytes() == expected, (
            f"input dtype {np.dtype(dtype).name}: the file must be the same bytes whatever integer dtype comes in "
            f"(tokens converted to uint16)."
        )

    def test_empty_array(self, tmp_path):
        p = tmp_path / "empty.bin"
        attr("write_datafile")(p, np.array([], dtype=np.int64))
        assert p.read_bytes() == header_bytes(n=0), "an empty token array should give just the 1024-byte header with n_tokens = 0"

    @pytest.mark.parametrize("bad", [65536, 70000, -1])
    def test_rejects_values_that_do_not_fit_uint16(self, tmp_path, bad):
        p = tmp_path / "bad.bin"
        # Without a check, numpy would silently store 65536 as 0, 70000 as 4464 and -1 as 65535 (notebook §4).
        try:
            attr("write_datafile")(p, np.array([5, bad, 6], dtype=np.int64))
        except (AssertionError, ValueError):
            return
        pytest.fail(
            f"write_datafile accepted the id {bad}, which does not fit uint16 (0..65535); it must raise "
            f"AssertionError or ValueError. If it raises nothing, the check is missing or runs AFTER the uint16 "
            f"conversion."
        )

    def test_largest_legal_value_accepted(self, tmp_path):
        p = tmp_path / "ok.bin"
        attr("write_datafile")(p, np.array([65535], dtype=np.int64))  # largest legal value must be accepted
        assert p.read_bytes()[1024:] == struct.pack("<H", 65535), "65535 is legal and must be stored as 0xFFFF"


# --------------------------------------------------------------------------- Task 2
class TestLoadDatafile:
    def test_reads_fixture_file(self):
        arr = attr("load_datafile")(SHARDS / "tiny40" / "tiny_train_000000.bin")
        assert isinstance(arr, np.memmap), (
            f"load_datafile must return an np.memmap (notebook §5 'Memory mapping'), observed {type(arr).__name__}. "
            f""
        )
        assert arr.dtype == np.uint16 and arr.shape == (40,), (
            f"expected dtype uint16 and shape (40,), observed {arr.dtype} and {arr.shape}. A shape of (552,) means the "
            f"header was not skipped (offset); (20,) or (10,) means the wrong dtype."
        )
        assert arr.tolist() == list(range(40)), f"expected tokens 0..39, observed {arr.tolist()}"

    def test_read_only(self):
        arr = attr("load_datafile")(SHARDS / "tiny40" / "tiny_train_000000.bin")
        assert not arr.flags.writeable, (
            "the memmap must be opened read-only (mode='r'), so a bug elsewhere can never overwrite a shard. "
            f""
        )

    def test_round_trip_with_extreme_ids(self, tmp_path):
        p = tmp_path / "rt.bin"
        tokens = np.array([0, 1, 50256, 65535, 12345, 0], dtype=np.int64)
        attr("write_datafile")(p, tokens)
        arr = attr("load_datafile")(p)
        assert isinstance(arr, np.memmap) and arr.dtype == np.uint16, (
            f"expected np.memmap of uint16, observed {type(arr).__name__} of {arr.dtype}"
        )
        assert arr.tolist() == tokens.tolist(), (
            f"round trip changed the tokens: wrote {tokens.tolist()}, read {arr.tolist()}."
        )

    def test_rejects_bad_magic(self, tmp_path):
        p = tmp_path / "m.bin"
        p.write_bytes(header_bytes(magic=20240521, n=2) + struct.pack("<2H", 1, 2))
        with pytest.raises(ValueError, match=r"(?i)magic"):
            attr("load_datafile")(p)

    def test_rejects_npy_file(self, tmp_path):
        """A numpy .npy file (what build-nanogpt writes) is not an llm.c file: its magic is wrong."""
        p = tmp_path / "x_train_000000.bin"
        with open(p, "wb") as f:
            np.save(f, np.arange(600, dtype=np.uint16))
        with pytest.raises(ValueError, match=r"(?i)magic"):
            attr("load_datafile")(p)

    def test_rejects_bad_version(self, tmp_path):
        p = tmp_path / "v.bin"
        p.write_bytes(header_bytes(version=2, n=2) + struct.pack("<2H", 1, 2))
        with pytest.raises(ValueError, match=r"(?i)version"):
            attr("load_datafile")(p)

    def test_rejects_wrong_size(self, tmp_path):
        # Truncated: header claims 10 tokens (1024 + 20 = 1044 bytes), the file has 5 (1034 bytes).
        # numpy's own memmap error also says "size", so the message must be YOURS: it must contain
        # both byte counts, 1044 and 1034 (notebook §12 table).
        p = tmp_path / "t.bin"
        p.write_bytes(header_bytes(n=10) + struct.pack("<5H", 1, 2, 3, 4, 5))
        with pytest.raises(ValueError, match=r"(?i)size|bytes") as info:
            attr("load_datafile")(p)
        msg = str(info.value)
        assert "1044" in msg and "1034" in msg, (
            f"truncated file (header says 10 tokens = 1044 bytes, file has 1034 bytes): the ValueError must come "
            f"from your size check and name both byte counts; observed message {msg!r}. A message without the "
            f"numbers is probably numpy's, i.e. no size check ran."
        )

    def test_rejects_oversized_file(self, tmp_path):
        # Header claims 5 tokens (1034 bytes); the file has 4 extra bytes (1038). numpy would happily map
        # the first 5 tokens, so only your size check can catch this.
        p = tmp_path / "o.bin"
        p.write_bytes(header_bytes(n=5) + struct.pack("<7H", 1, 2, 3, 4, 5, 6, 7))
        try:
            attr("load_datafile")(p)
        except ValueError as e:
            assert re.search(r"(?i)size|bytes", str(e)), (
                f"oversized file: ValueError raised, but its message should mention 'size' or 'bytes'; observed {e!r}"
            )
            return
        pytest.fail(
            "load_datafile accepted a file whose header says 5 tokens (1034 bytes) but which has 1038 bytes; it "
            f"must raise ValueError (the size must be exactly 1024 + 2 * n_tokens)."
        )


# --------------------------------------------------------------------------- Task 3
CASES = json.loads((FIXTURES / "tokenize_cases.json").read_text(encoding="utf-8"))["cases"]


class _FakeTokenizer:
    """A stand-in tokenizer with a made-up eot id, to check which attributes are used."""

    eot_token = 7

    def __init__(self, ids):
        self._ids = ids

    def encode_ordinary(self, text):
        return list(self._ids)

    def encode(self, text, allowed_special=frozenset()):
        raise AssertionError("tokenize_document must call encode_ordinary, not encode")


class TestTokenizeDocument:
    def test_hello_world(self):
        out = attr("tokenize_document")("hello world", tiktoken_tok())
        assert isinstance(out, np.ndarray) and out.dtype == np.uint16, (
            f"expected a numpy uint16 array, observed {type(out).__name__}"
            f"{' of ' + str(out.dtype) if hasattr(out, 'dtype') else ''}."
        )
        assert out.tolist() == [50256, 31373, 995], (
            f"tokenize_document('hello world'): expected [50256, 31373, 995] (end-of-text FIRST), observed "
            f"{out.tolist()}."
        )

    @pytest.mark.parametrize("case", CASES, ids=[repr(c["text"][:20]) for c in CASES])
    def test_matches_tiktoken_fixture(self, case):
        out = attr("tokenize_document")(case["text"], tiktoken_tok())
        assert out.tolist() == case["ids"], (
            f"text {case['text']!r}: expected {case['ids']}, observed {out.tolist()}."
        )

    def test_literal_endoftext_text_is_not_a_boundary(self):
        text = CASES[2]["text"]
        assert "<|endoftext|>" in text
        out = attr("tokenize_document")(text, tiktoken_tok()).tolist()
        assert out.count(50256) == 1 and out[0] == 50256, (
            f"the text contains the characters '<|endoftext|>'; only the FIRST id may be 50256, observed {out}. "
            f""
        )

    def test_empty_document(self):
        out = attr("tokenize_document")("", tiktoken_tok())
        assert out.tolist() == [50256], f"an empty document is just the end-of-text id: expected [50256], observed {out.tolist()}"

    def test_uses_the_tokenizers_eot_and_encode_ordinary(self):
        out = attr("tokenize_document")("anything", _FakeTokenizer([3, 4]))
        assert out.tolist() == [7, 3, 4], (
            f"with a tokenizer whose eot_token is 7 and whose encode_ordinary returns [3, 4], expected [7, 3, 4], "
            f"observed {out.tolist()}: read the id from tokenizer.eot_token."
        )

    def test_rejects_ids_that_do_not_fit_uint16(self):
        with pytest.raises((AssertionError, ValueError)):
            attr("tokenize_document")("anything", _FakeTokenizer([3, 70000]))

    def test_agrees_with_your_gpt2_tokenizer(self):
        """Runs only once your Module 06 GPT2Tokenizer exists; skipped otherwise."""
        tokenize_document = attr("tokenize_document")
        try:
            Tok = learner_attr("mygpt.tokenizer.gpt2", "GPT2Tokenizer", "M06")
        except NotImplementedError:
            pytest.skip("Module 06 GPT2Tokenizer not written yet; this comparison runs once it is")
        tiktoken_tok()  # skip early if the assets are unavailable
        mine = Tok.from_pretrained()
        for case in CASES:
            out = tokenize_document(case["text"], mine).tolist()
            assert out == case["ids"], (
                f"with YOUR Module 06 GPT2Tokenizer, text {case['text']!r}: expected {case['ids']}, observed {out}. "
                f"If the tiktoken tests above pass, the difference is in Module 06 (re-run its tests)."
            )


# --------------------------------------------------------------------------- Task 8
PREP = json.loads((FIXTURES / "shakespeare_prepare.json").read_text(encoding="utf-8"))


def _n_tokens_in_header(path: Path) -> int:
    return struct.unpack("<3i", path.read_bytes()[:12])[2]


def _check_run(out_dir: Path, run: dict):
    expected = run["files"]
    got_names = sorted(p.name for p in out_dir.glob("*.bin"))
    assert got_names == sorted(expected), (
        f"files written to --out_dir: expected {sorted(expected)}, observed {got_names}. notebook §11 rules 3-5. "
        f""
    )
    counts = {name: _n_tokens_in_header(out_dir / name) for name in got_names}
    exp_counts = {name: e["n_tokens"] for name, e in expected.items()}
    assert counts == exp_counts, (
        f"token counts per file: expected {exp_counts}, observed {counts}. The val file must hold the first "
        f"{run['n_val_docs']} whole documents (rule 2); train files hold exactly --shard_size tokens except the "
        f"last (rule 4)."
    )
    for name, e in expected.items():
        data = (out_dir / name).read_bytes()
        first, last = struct.unpack("<H", data[1024:1026])[0], struct.unpack("<H", data[-2:])[0]
        assert (first, last) == (e["first"], e["last"]), (
            f"{name}: expected first and last token ({e['first']}, {e['last']}), observed ({first}, {last}). "
            f""
        )
        assert hashlib.sha256(data).hexdigest() == e["sha256"], (
            f"{name}: counts and end tokens are right but the bytes differ from the expected file (SHA-256). "
            f"Check document order and that every document starts with 50256."
        )


class TestPrepareMain:
    def test_shakespeare_200k_shards(self, tmp_path):
        tiktoken_tok()
        run = PREP["runs"][0]
        attr("main")(run["argv"] + ["--out_dir", str(tmp_path / "shakespeare")])
        _check_run(tmp_path / "shakespeare", run)

    def test_val_and_train_meet_at_a_document_boundary(self, tmp_path):
        tiktoken_tok()
        run = PREP["runs"][0]
        out = tmp_path / "s"
        attr("main")(run["argv"] + ["--out_dir", str(out)])
        val = out / "shakespeare_val_000000.bin"
        train0 = out / "shakespeare_train_000000.bin"
        assert val.exists() and train0.exists(), f"expected {val.name} and {train0.name} in --out_dir"
        first_train = struct.unpack("<H", train0.read_bytes()[1024:1026])[0]
        assert first_train == 50256, (
            f"the first train token must be 50256 (a document start): the val/train cut must fall between "
            f"documents, never inside one. Observed {first_train}."
        )
        n_val = _n_tokens_in_header(val)
        assert 100_000 <= n_val < 100_000 + 2_000, (
            f"default --val_tokens for shakespeare is 100,000: the val file should hold at least that many tokens "
            f"(whole documents, so slightly more); observed {n_val}."
        )

    def test_max_tokens_val_tokens_and_small_shards(self, tmp_path):
        tiktoken_tok()
        run = PREP["runs"][1]
        attr("main")(run["argv"] + ["--out_dir", str(tmp_path / "small")])
        _check_run(tmp_path / "small", run)

    def test_max_tokens_reached_exactly_stops_there(self, tmp_path):
        # notebook §11 rule 1: before taking each next document, stop if the tokens taken so far are
        # >= max_tokens. With tiktoken, the first 28 tiny-Shakespeare documents (each counted with
        # its leading 50256) total exactly 1,000 tokens; document 29 has 63 tokens. So with
        # --max_tokens 1000 the check before document 29 sees 1000 >= 1000 and stops: 1,000 tokens
        # in all. (Rule 2 with --val_tokens 100: the first 7 documents, 109 tokens, go to val;
        # the remaining 891 form one train file under --shard_size 10000.)
        tiktoken_tok()
        out = tmp_path / "exact"
        attr("main")(["--source", "shakespeare", "--tokenizer", "tiktoken", "--shard_size", "10000",
                      "--val_tokens", "100", "--max_tokens", "1000", "--out_dir", str(out)])
        counts = {p.name: _n_tokens_in_header(p) for p in sorted(out.glob("*.bin"))}
        expected = {"shakespeare_train_000000.bin": 891, "shakespeare_val_000000.bin": 109}
        assert counts == expected, (
            f"--max_tokens 1000 when the first 28 documents total exactly 1000 tokens: expected files and token "
            f"counts {expected}, observed {counts}. A train count of 954 (= 891 + 63) means one more document was "
            f"taken after the total had reached max_tokens: rule 1 stops at >=, not >."
        )

    def test_command_line_entry(self, tmp_path):
        tiktoken_tok()
        attr("main")  # must exist
        out = tmp_path / "cli"
        cmd = [sys.executable, "-m", "mygpt.data.prepare", "--source", "shakespeare", "--out_dir", str(out),
               "--tokenizer", "tiktoken", "--shard_size", "1000", "--val_tokens", "1000", "--max_tokens", "3000"]
        r = subprocess.run(cmd, cwd=REPO_ROOT, capture_output=True, text=True, timeout=120)
        names = sorted(p.name for p in out.glob("*.bin")) if out.exists() else []
        assert r.returncode == 0 and names, (
            f"`python -m mygpt.data.prepare ...` should run main and write files. Return code {r.returncode}, "
            f"files {names}.\nstderr (last 800 chars):\n{r.stderr[-800:]}\nIf no files and no error: the "
            f"`if __name__ == \"__main__\":` block is missing (notebook §11)."
        )


@pytest.mark.network
def test_fineweb_tiny_prepare(tmp_path):
    """Streams a few FineWeb-Edu documents (network + `uv sync --extra data`)."""
    pytest.importorskip("datasets")
    tiktoken_tok()
    out = tmp_path / "fw"
    attr("main")(["--source", "fineweb", "--out_dir", str(out), "--tokenizer", "tiktoken",
                  "--max_tokens", "20000", "--val_tokens", "5000", "--shard_size", "10000"])
    names = sorted(p.name for p in out.glob("*.bin"))
    assert names[-1] == "edufineweb_val_000000.bin" and names[0] == "edufineweb_train_000000.bin", names
    total = sum(_n_tokens_in_header(out / n) for n in names)
    assert total >= 20000, f"expected at least --max_tokens = 20000 tokens in total, observed {total}"
