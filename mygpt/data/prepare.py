"""Module 10 — turn documents into llm.c-format token files ("shards").

Everything in this file is YOURS to write: there are no ``def`` lines yet. This docstring
is the CONTRACT: the names, signatures and behavior the tests (and Modules 11-15) rely
on. Read ``modules/10_data_pipeline/10_data_pipeline.ipynb`` first; it defines every term used here
(document, ``<|endoftext|>``, uint16, header, magic number, memory map, shard, val split).

Allowed: the standard library (``argparse``, ``pathlib``, ``sys``, ...), ``numpy``, the
provided ``mygpt_support.datasets`` and ``mygpt_support.tiktoken_backend``, and your own
``mygpt`` code (your Module 06 ``GPT2Tokenizer``).

CONTRACT
========

Constants
---------
``HEADER_INTS = 256``      number of int32 values in the header (256 * 4 = 1024 bytes)
``MAGIC = 20240520``       first header value; identifies the file type
``VERSION = 1``            second header value; the format version

The file format (llm.c-compatible, little-endian)
-------------------------------------------------
    bytes 0 .. 1023      header: 256 int32 values
                         [MAGIC, VERSION, n_tokens, 0, 0, ..., 0]
    bytes 1024 ..        n_tokens uint16 values, the token ids in order
    total size           1024 + 2 * n_tokens bytes

Functions
---------
``write_datafile(path: str | Path, tokens: np.ndarray) -> None``
    Write ``tokens`` (a 1-D numpy array of ANY integer dtype) to ``path`` in the format
    above, tokens stored as uint16. Before writing, check that every value is in
    ``0 .. 65535``; if not, raise (``AssertionError`` or ``ValueError``) instead of letting
    numpy wrap the value around. An empty array is allowed (header with n_tokens = 0).
    The parent directory must already exist.
    Example: ``write_datafile("a.bin", np.array([50256, 7], dtype=np.int64))`` writes a
    1028-byte file whose header starts ``20240520, 1, 2``.

``load_datafile(path: str | Path) -> np.ndarray``
    Open a file written by ``write_datafile`` and return its tokens as an ``np.memmap``
    of dtype uint16 and shape ``(n_tokens,)``, opened read-only. Validate first and raise
    ``ValueError`` with a message that names the problem if:
      * the first header value is not ``MAGIC`` (message contains the word "magic"),
      * the second is not ``VERSION`` (message contains "version"),
      * the file size is not ``1024 + 2 * n_tokens`` (message contains "size" or
        "bytes" AND both numbers: the expected byte count and the actual one; check
        this BEFORE building the memmap, so a truncated or oversized file is caught
        by your check, not by numpy's).
    Example: after the write above, ``load_datafile("a.bin")`` is a memmap equal to
    ``[50256, 7]`` with dtype uint16.

``tokenize_document(text: str, tokenizer) -> np.ndarray``
    ``tokenizer`` is any object with ``eot_token`` (an int, 50256) and
    ``encode_ordinary(text) -> list[int]``: your ``GPT2Tokenizer`` or the provided
    ``TiktokenGPT2``. Return a 1-D uint16 array: the end-of-text id FIRST, then the
    document's ids from ``encode_ordinary`` (never ``encode``: a web page that contains
    the literal text "<|endoftext|>" must not create a document boundary). Check that
    every id is in ``0 .. 65535`` before converting.
    Example: ``tokenize_document("hello world", tok)`` -> ``array([50256, 31373, 995],
    dtype=uint16)``.

``main(argv: list[str] | None = None) -> None``
    Command-line entry point. Parse ``argv`` with ``argparse`` (``None`` means "use
    ``sys.argv[1:]``", which ``argparse`` does by itself). Options:
      --source {shakespeare,fineweb}  required. shakespeare: provided
                                      ``iter_shakespeare_docs()``; fineweb: provided
                                      ``iter_fineweb_edu_docs()`` (network)
      --out_dir PATH                  required; create it if missing
      --shard_size N                  tokens per train shard, default 100_000_000
      --max_tokens N                  optional cap on tokens taken (default: no cap)
      --val_tokens N                  default 100_000 for shakespeare, 100_000_000 for fineweb
      --tokenizer {mine,tiktoken}     default mine = ``GPT2Tokenizer.from_pretrained()``;
                                      tiktoken = provided ``TiktokenGPT2()``
    Rules for the files it produces (notebook §11 has a worked example):
      - Documents are used in source order, each tokenized with ``tokenize_document``.
      - ``max_tokens`` cap: whole documents are taken until the tokens taken reach
        ``max_tokens`` (``>=``); the document that reaches it is kept whole, no later
        one is used.
      - Val/train split by document: a document goes to val if the val tokens before it
        are fewer than ``val_tokens``; every later document goes to train, so the
        boundary is a document boundary.
      - All val documents are in ONE file ``{prefix}_val_000000.bin``.
      - The train documents, as one concatenated stream, are in files of exactly
        ``shard_size`` tokens: ``{prefix}_train_000000.bin``, ``..._000001.bin``, ...;
        the last train file holds the remainder (if any). A train document MAY span two
        train files.
      - ``prefix`` is ``shakespeare`` or ``edufineweb`` according to ``--source``.
    Example: ``main(["--source", "shakespeare", "--out_dir", "data/shakespeare",
    "--shard_size", "200000"])`` writes shakespeare_val_000000.bin and two train files.

``python -m mygpt.data.prepare ...`` must call ``main`` with the command-line words
(notebook §11 explains the standard block that does this).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
import os
import numpy as np

from mygpt.tokenizer.gpt2 import GPT2Tokenizer
from mygpt_support.tiktoken_backend import TiktokenGPT2
from mygpt_support.datasets import iter_shakespeare_docs, iter_fineweb_edu_docs

# Write your code below this line.
HEADER_INTS = 256
MAGIC = 20240520
VERSION = 1

def write_datafile(path: str | Path, tokens: np.ndarray):
  assert ((0 <= tokens) & (tokens <= 65535)).all(), "all tokens must be <= 65535"
  raw = np.array(tokens, dtype=np.uint16).tobytes()
  header = np.zeros(HEADER_INTS, dtype=np.int32)
  header[0] = MAGIC
  header[1] = VERSION
  header[2] = len(tokens)
  with open(path, "wb") as f:
    f.write(header.tobytes())
    f.write(raw)

def load_datafile(path: str | Path):
  m = np.fromfile(path, dtype=np.int32, count=HEADER_INTS)
  if m[0] != MAGIC:
    raise ValueError("magic number doesn't match")
  if m[1] != VERSION:
    raise ValueError("version doesn't match")
  if os.path.getsize(path) != 1024 + 2 * m[2]:
    raise ValueError(f"file size->{os.path.getsize(path)} doesn't match header info->{1024 + 2 * m[2]}")
  tokens = np.memmap(path, dtype=np.uint16, mode="r", offset=1024, shape=(m[2],))
  return tokens

def tokenize_document(text: str, tokenizer):
  tokens_list = tokenizer.encode_ordinary(text)
  tokens_list = [tokenizer.eot_token] + tokens_list
  tokens = np.array(tokens_list)
  assert ((0 <= tokens) & (tokens <= 65535)).all(), "all tokens must be <= 65535"
  return  np.array(tokens, dtype=np.uint16)

def main(argv: list[str] | None = None):  
  p = argparse.ArgumentParser(description="Build tokenized shards")
  p.add_argument("--source", choices=["shakespeare", "fineweb"], required=True)
  p.add_argument("--out_dir", required=True)
  p.add_argument("--shard_size", type=int, default=100_000_000)
  p.add_argument("--max_tokens", type=int, default=None)
  p.add_argument("--val_tokens", type=int, default=None)
  p.add_argument("--tokenizer", choices=["mine", "tiktoken"], default="mine")
  args = p.parse_args(argv)
  if args.val_tokens is None:
    args.val_tokens = 100_000 if args.source == "shakespeare" else 100_000_000

  out_dir = Path(args.out_dir)
  out_dir.mkdir(parents=True, exist_ok=True)

  tokenizer = GPT2Tokenizer.from_pretrained() if args.tokenizer == "mine" else TiktokenGPT2()
  docs = iter_shakespeare_docs() if args.source == "shakespeare" else iter_fineweb_edu_docs()
  prefix = "shakespeare" if args.source == "shakespeare" else "edufineweb"
  
  total = 0
  val_count = 0
  val_arrays = []
  train_arrays = []
  train_count = 0
  i = 0

  for text in docs:
    if args.max_tokens is not None and total >= args.max_tokens:
      break
    toks = tokenize_document(text, tokenizer)
    total += len(toks)
    if val_count < args.val_tokens:
      val_arrays.append(toks)
      val_count += len(toks)
    else:
      train_arrays.append(toks)
      train_count += len(toks) 
      
      while train_count >= args.shard_size:
        joined = np.concatenate(train_arrays)
        write_datafile(out_dir / f"{prefix}_train_{i:06d}.bin", joined[:args.shard_size])
        train_arrays = [joined[args.shard_size:]]
        train_count = len(joined[args.shard_size:])
        i += 1
  if train_count > 0:
    joined = np.concatenate(train_arrays)
    write_datafile(out_dir / f"{prefix}_train_{i:06d}.bin", joined[:args.shard_size])

  write_datafile(out_dir / f"{prefix}_val_000000.bin", np.concatenate(val_arrays))

if __name__ == "__main__":
  main() 
