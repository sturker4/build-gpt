"""Module 06 — a GPT-2-compatible tokenizer: OpenAI's published merges, applied exactly GPT-2's way.

Everything in this file is YOURS to write: there are no ``def`` or ``class`` lines yet.
This docstring is the CONTRACT: the names, signatures and behavior the tests (and Module
10 onward) rely on. Read ``modules/06_gpt2_tokenizer/06_gpt2_tokenizer.ipynb`` first; it defines every
term used here (pre-tokenization, chunk, byte-to-unicode table, rank, ``encoder.json``,
``vocab.bpe``, special token) with worked examples.

Allowed in this file: the standard library (``json``, ``pathlib``, ...), the third-party
``regex`` library, ``mygpt_support.assets`` (provided download helper), and your own
Module 05 code (``from mygpt.tokenizer.bpe import get_stats, merge`` is allowed and
encouraged). Forbidden: ``tiktoken``, ``transformers`` and any other tokenizer library
(a test scans the imports).

CONTRACT
========

Module-level names
------------------

``bytes_to_unicode() -> dict[int, str]``
    GPT-2's byte-to-unicode table: a dict with exactly 256 entries, keys ``0..255``,
    each value a ONE-character string, all 256 values distinct. Rule (notebook §4):
      * the 188 "printable" bytes, i.e. ``ord("!")..ord("~")`` (33..126),
        ``ord("¡")..ord("¬")`` (161..172) and ``ord("®")..ord("ÿ")`` (174..255), map to
        themselves: ``b -> chr(b)``;
      * the other 68 bytes, taken in increasing order, map to ``chr(256)``,
        ``chr(257)``, ..., ``chr(323)``.
    Examples: ``bytes_to_unicode()[ord("A")] == "A"``; ``[0] == "Ā"`` (chr 256);
    ``[32] == "Ġ"`` (chr 288, the space); ``[10] == "Ċ"`` (chr 266, the newline).

``pretokenize(text: str) -> list[str]``
    Split ``text`` into GPT-2's chunks: all non-overlapping matches, left to right, of
    the pattern given in notebook §5 (use ``regex.findall``; Python's built-in ``re``
    cannot read ``\\p{L}``). Joining the chunks gives back ``text`` exactly.
    Example: ``pretokenize("don't I'll") == ["don", "'t", " I", "'ll"]``;
    ``pretokenize("") == []``.

One class
---------

``class GPT2Tokenizer``

    Class attributes
        ``n_vocab: int = 50257``   — number of token ids (0..50256).
        ``eot_token: int = 50256`` — id of the special token ``"<|endoftext|>"``.

    ``GPT2Tokenizer(encoder: dict[str, int], merges: list[tuple[str, str]])``
        ``encoder`` maps token strings (written in the byte-to-unicode alphabet, e.g.
        ``"Ġworld"``, plus ``"<|endoftext|>"``) to ids. ``merges`` lists merge pairs in
        rank order: ``merges[0]`` has rank 0 (applied first). The constructor stores:
          ``self.encoder``   — the dict as given (token string -> id);
          ``self.decoder``   — its inverse (id -> token string);
          ``self.bpe_ranks`` — ``dict[tuple[str, str], int]``: pair -> rank, i.e.
                               ``{merges[r]: r for every r}``.
        Anything else you want to keep (byte tables, a cache) is up to you.
        Tiny example: ``GPT2Tokenizer({"a": 0, "b": 1, "ab": 2}, [("a", "b")])`` has
        ``bpe_ranks == {("a", "b"): 0}`` and ``decoder == {0: "a", 1: "b", 2: "ab"}``.

    ``from_pretrained(cls, assets_dir: str | Path | None = None) -> GPT2Tokenizer``
        A ``@classmethod``. Get the two files with
        ``get_gpt2_tokenizer_assets(assets_dir)`` (imported below; it returns
        ``(encoder_json_path, vocab_bpe_path)`` and downloads them once if needed), read
        them (notebook §4 describes both formats; skip the ``#version`` header line and
        the empty string after the final newline), and return ``cls(encoder, merges)``.
        Result: ``len(tok.encoder) == 50257``, ``len(tok.bpe_ranks) == 50000``,
        ``tok.bpe_ranks[("Ġ", "t")] == 0``.

    ``encode_ordinary(self, text: str) -> list[int]``
        Encode ``text`` treating EVERYTHING as ordinary text (the characters
        ``<|endoftext|>`` are encoded like any other characters; id 50256 is never
        produced). Rules (notebook §11):
          1. ``pretokenize`` the text into chunks;
          2. for each chunk independently: take its UTF-8 bytes, map each byte through
             the byte-to-unicode table to get a list of one-character strings, then
             repeatedly merge the present pair with the LOWEST rank in ``bpe_ranks``
             until no present pair has a rank (the Module 05 encode rule, with ranks
             instead of ids);
          3. map every resulting token string to its id with ``encoder``; concatenate
             the chunks' ids in order.
        Merges never cross chunk boundaries.
        Examples: ``encode_ordinary("hello world") == [31373, 995]``;
        ``encode_ordinary("") == []``.

    ``encode(self, text: str, allowed_special: set[str] = frozenset()) -> list[int]``
        Like ``encode_ordinary``, except for the special token string
        ``"<|endoftext|>"``:
          * if it occurs in ``text`` and is NOT in ``allowed_special``: raise
            ``ValueError`` (this matches ``tiktoken``'s default, which protects you from
            untrusted text silently inserting document boundaries);
          * if it is in ``allowed_special``: each occurrence becomes the single id
            50256, and the text between occurrences is encoded with
            ``encode_ordinary``.
        Examples: ``encode("hi") == encode_ordinary("hi")``;
        ``encode("<|endoftext|>", allowed_special={"<|endoftext|>"}) == [50256]``;
        ``encode("<|endoftext|>")`` raises ``ValueError``.

    ``decode(self, ids: list[int]) -> str``
        ids -> token strings (``decoder``) -> one string -> bytes, through the INVERSE
        byte-to-unicode table, one byte per character -> text with
        ``.decode("utf-8", errors="replace")``. Id 50256 decodes to ``"<|endoftext|>"``.
        Examples: ``decode([31373, 995]) == "hello world"``;
        ``decode([8582]) == "\\ufffd"`` (the first part of 🙂's bytes only).
        Round trip: ``decode(encode_ordinary(s)) == s`` for every string ``s``.
"""

from __future__ import annotations

import json
from pathlib import Path

import regex

from mygpt_support.assets import get_gpt2_tokenizer_assets

# Optional: reuse your Module 05 helpers (they work on lists of strings too; notebook §6).
# from mygpt.tokenizer.bpe import get_stats, merge

# Write your code below this line.

def bytes_to_unicode():
  table = {}
  regulars = list(range(33, 127)) + list(range(161, 173)) + list(range(174, 256))
  count = 0
  for i in range(256):
    if i in regulars:
      table[i] = chr(i)
    else:
      table[i] = chr(count + 256)
      count += 1

  return table

def pretokenize(text):
  return regex.findall(r"'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+", text)

class GPT2Tokenizer():
  n_vocab = 50257
  eot_token = 50256
  
  def __init__(self, encoder, merges):
    self.encoder = encoder
    self.decoder = {v: k for k, v in self.encoder.items()}
    self.bpe_ranks = {merges[i]: i for i in range(len(merges))}
    self.byte_table = bytes_to_unicode()
    self.cache = {} #keeps track of common chunks like " the"
    
  def encode_helper(self, text):
     tokens = [self.byte_table[byte] for byte in list(text.encode("utf-8"))]
     loop = True
     merges = self.bpe_ranks
     while loop:
       stop = len(tokens) - 1
       counter = 0
       index = 0
       loop = False
       pairs = list(zip(tokens, tokens[1:]))
       #print(pairs)
       if len(pairs) < 1:
         break
       pair = min(pairs, key=lambda p: merges.get(p, 10**9))
       if pair in merges:
         while counter < stop:
           if pair == (tokens[index], tokens[index+1]):
             del tokens[index+1]
             tokens[index] = pair[0] + pair[1]
             loop = True
           else:
             index += 1
           counter += 1
           # print(f"tokens: {tokens}, counter: {counter}, index: {index}")
     return tokens

  def encode_ordinary(self, text):
    chunks = pretokenize(text)
    final = []
    for chunk in chunks:
      if chunk in self.cache:
        final += self.cache[chunk]
        continue
      merged_str = self.encode_helper(chunk) 
      add_2_cache = []
      for s in merged_str:
        token = self.encoder[s]
        final.append(token)
        add_2_cache.append(token)
      self.cache[chunk] = add_2_cache
      if len(self.cache) > 5000:
        self.cache = {}
    return final
  
  @classmethod
  def from_pretrained(cls, assets_dir=None):
    encoder_path, bpe_path = get_gpt2_tokenizer_assets(assets_dir)
    encoder = json.loads(Path(encoder_path).read_text(encoding="utf-8"))
    merges = []
    with open(bpe_path, encoding="utf-8") as f:
      next(f)
      for line in f:
        merges.append(tuple(line.split()))
    return cls(encoder, merges)

  def encode(self, text, allowed_special=frozenset()):
    specials = ["<|endoftext|>"]
    for s in specials:
      if s in text and s not in allowed_special:
        raise ValueError(f"text contains disallowed special token {s}")
    allowed = [s for s in specials if s in allowed_special]
    if not allowed:
      return self.encode_ordinary(text)
    pattern = "(" + "|".join(regex.escape(s) for s in allowed) + ")"
    ids = []
    for piece in regex.split(pattern, text):
      if piece in allowed:
        ids.append(self.encoder[piece])
      else:
        ids += self.encode_ordinary(piece)
    return ids

  def decode(self, ids):
    text = "".join(self.decoder[i] for i in ids)
    byte_decoder = {v: k for k, v in self.byte_table.items()}
    raw = bytes(byte_decoder[c] for c in text)
    return raw.decode("utf-8", errors="replace")
