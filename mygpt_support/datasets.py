"""Document sources for Module 10's data preparation (PROVIDED — nothing here is learner-owned).

Both functions are *generators*: calling one returns an object you loop over with
``for text in iter_shakespeare_docs(): ...``, and each loop step produces the next
document as a Python string. Nothing is read ahead, so a source with millions of
documents never has to fit in memory.

``iter_shakespeare_docs()``
    Tiny Shakespeare (vendored, 1,115,394 characters) cut into documents at every blank
    line, i.e. split on ``"\\n\\n"``; pieces that are empty or whitespace-only are skipped,
    the others are yielded unchanged. 7,222 documents (speeches and stage directions).

``iter_fineweb_edu_docs(max_docs=None)``
    Streams the ``text`` field of ``HuggingFaceFW/fineweb-edu``, config ``sample-10BT``
    (about 10 billion GPT-2 tokens, license ODC-BY), in the dataset's fixed order, over
    the network. "Streaming" means records are downloaded in pieces as you iterate
    instead of downloading the whole 28 GB dataset first, so taking the first 20 million
    tokens downloads roughly that much text plus some read-ahead.
    Needs the optional ``datasets`` library: ``uv sync --extra data``. Stops after
    ``max_docs`` documents if given.
"""

from __future__ import annotations

from collections.abc import Iterator

from mygpt_support.data import load_tinyshakespeare

FINEWEB_EDU_REPO = "HuggingFaceFW/fineweb-edu"
FINEWEB_EDU_CONFIG = "sample-10BT"
# Verified against the Hugging Face dataset API on 2026-10-13. Pinning keeps the
# ordered document split stable. Record this revision in the Module 15 manifest.
FINEWEB_EDU_REVISION = "87f09149ef4734204d70ed1d046ddc9ca3f2b8f9"


def iter_shakespeare_docs() -> Iterator[str]:  # PROVIDED — do not edit
    """Yield tiny Shakespeare's blank-line-separated pieces (7,222 documents), in order."""
    for piece in load_tinyshakespeare().split("\n\n"):
        if piece.strip():
            yield piece


def iter_fineweb_edu_docs(max_docs: int | None = None) -> Iterator[str]:  # PROVIDED — do not edit
    """Yield FineWeb-Edu sample-10BT document texts, streamed in dataset order (network)."""
    try:
        from datasets import load_dataset
    except ImportError as e:  # the optional extra is not installed
        raise ImportError(
            "Streaming FineWeb-Edu needs the optional 'datasets' library. Install it with\n"
            "    uv sync --extra data\n"
            "and re-run. (Tiny Shakespeare needs no extra install: --source shakespeare.)"
        ) from e
    ds = load_dataset(FINEWEB_EDU_REPO, name=FINEWEB_EDU_CONFIG, split="train", streaming=True,
                      revision=FINEWEB_EDU_REVISION)
    for i, record in enumerate(ds):
        if max_docs is not None and i >= max_docs:
            return
        yield record["text"]
