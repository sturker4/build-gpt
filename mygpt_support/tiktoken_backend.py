"""tiktoken behind the GPT2Tokenizer interface (PROVIDED — nothing here is learner-owned).

``TiktokenGPT2`` exposes the same four names Module 10 needs from your Module 06
``GPT2Tokenizer`` (``encode_ordinary``, ``encode``, ``decode``, ``eot_token``), but the
work is done by ``tiktoken``, OpenAI's fast tokenizer library written in Rust.

Why it exists: your pure-Python tokenizer is the specification, and it is fast enough for
tiny Shakespeare (about a third of a million tokens). The real run in Module 15 tokenizes
about ten billion tokens, where pure Python would take days. The course therefore allows
``tiktoken`` as the fast equivalent, but only after an agreement test shows it produces
exactly your ids (Module 06 has a 2,000-line agreement test; Module 15 repeats it on at
least 1,000 FineWeb-Edu documents). Module 10's tests use this class so they do not
depend on your Module 06 code; one extra test compares the two when yours exists.

The encoding is built from the SAME two files your tokenizer reads
(``mygpt_support.assets``, cached in ``~/.cache/mygpt/gpt2/``), with tiktoken's published
GPT-2 split pattern, so no second download is needed. The result is identical to
``tiktoken.get_encoding("gpt2")`` (checked when this file was written, tiktoken 0.14.0).

Usage::

    from mygpt_support.tiktoken_backend import TiktokenGPT2
    tok = TiktokenGPT2()
    tok.encode_ordinary("hello world")   # [31373, 995]
    tok.eot_token                         # 50256
"""

from __future__ import annotations

from pathlib import Path

from mygpt_support.assets import get_gpt2_tokenizer_assets

EOT_STRING = "<|endoftext|>"


class TiktokenGPT2:  # PROVIDED — do not edit
    """GPT-2's tokenizer via tiktoken, with the Module 06 ``GPT2Tokenizer`` method names."""

    n_vocab: int = 50257
    eot_token: int = 50256

    def __init__(self, assets_dir: str | Path | None = None):
        import tiktoken
        from tiktoken.load import data_gym_to_mergeable_bpe_ranks
        from tiktoken_ext.openai_public import r50k_pat_str

        enc_path, bpe_path = get_gpt2_tokenizer_assets(assets_dir)
        self._enc = tiktoken.Encoding(
            name="gpt2_from_mygpt_cache",
            pat_str=r50k_pat_str,
            mergeable_ranks=data_gym_to_mergeable_bpe_ranks(str(bpe_path), str(enc_path)),
            special_tokens={EOT_STRING: self.eot_token},
        )

    def encode_ordinary(self, text: str) -> list[int]:
        """Every character is ordinary text; id 50256 is never produced."""
        return self._enc.encode_ordinary(text)

    def encode(self, text: str, allowed_special: set[str] = frozenset()) -> list[int]:
        """Like ``encode_ordinary``, but ``<|endoftext|>`` becomes 50256 if allowed, else ValueError."""
        return self._enc.encode(text, allowed_special=set(allowed_special), disallowed_special="all")

    def decode(self, ids: list[int]) -> str:
        """ids -> text (invalid UTF-8 fragments become U+FFFD)."""
        return self._enc.decode(list(ids), errors="replace")
