"""Download and cache published GPT-2 assets (PROVIDED — nothing here is learner-owned).

Module 06 needs GPT-2's two tokenizer files, published by OpenAI next to the original
GPT-2 model release:

- ``encoder.json`` (1,042,301 bytes): a JSON object mapping each of the 50,257 token
  strings to its id.
- ``vocab.bpe`` (456,318 bytes): a version header line followed by the 50,000 merges, one
  per line, in rank order.

They are downloaded once (about 1.5 MB in total) into ``~/.cache/mygpt/gpt2/`` and
reused offline afterwards. Set the environment variable ``MYGPT_CACHE`` to use another
cache root (files then go to ``$MYGPT_CACHE/gpt2/``). Every file is checked against the
SHA-256 recorded below; these are the same hashes ``tiktoken`` (v0.14.0) expects for
its ``gpt2`` encoding, so both libraries read byte-identical files.

Usage::

    from mygpt_support.assets import get_gpt2_tokenizer_assets
    encoder_json_path, vocab_bpe_path = get_gpt2_tokenizer_assets()

Source URLs and hashes recorded 2026-10-13.

Module 09 adds OpenAI's trained GPT-2 small (124M) weights, as distributed by Hugging
Face in the ``gpt2`` repository (now ``openai-community/gpt2``):

- ``model.safetensors`` (548,105,171 bytes, about 548 MB): the 148 named tensors listed
  in ``mygpt_support/hf_keys.py``.

It is downloaded once with ``huggingface_hub.hf_hub_download`` (pinned to repository
commit ``607a30d783dfa663caf39e06633721c8d4cfcd7e``) into ``~/.cache/mygpt/gpt2/`` next to
the tokenizer files, and verified against the SHA-256 below (the same value Hugging Face
publishes as the file's LFS hash). Usage::

    from mygpt_support.assets import get_gpt2_weights, gpt2_weights_cached
    path = get_gpt2_weights()          # downloads once (548 MB), then offline
    gpt2_weights_cached()              # the cached Path, or None (never downloads)
"""

from __future__ import annotations

import hashlib
import os
import urllib.error
import urllib.request
from pathlib import Path

_GPT2_BASE_URL = "https://openaipublic.blob.core.windows.net/gpt-2/models/124M"

# file name -> (url, sha256, size in bytes)
GPT2_TOKENIZER_FILES: dict[str, tuple[str, str, int]] = {
    "encoder.json": (
        f"{_GPT2_BASE_URL}/encoder.json",
        "196139668be63f3b5d6574427317ae82f612a97c5d1cdaf36ed2256dbf636783",
        1_042_301,
    ),
    "vocab.bpe": (
        f"{_GPT2_BASE_URL}/vocab.bpe",
        "1ce1664773c50f3e0cc8842619a93edc4624525b728b188a9e0be33b7726adc5",
        456_318,
    ),
}


class AssetDownloadError(RuntimeError):  # PROVIDED — do not edit
    """Raised when an asset is not cached and cannot be downloaded (e.g. no network)."""


def cache_root() -> Path:  # PROVIDED — do not edit
    """Return the cache root: ``$MYGPT_CACHE`` if set, else ``~/.cache/mygpt``."""
    env = os.environ.get("MYGPT_CACHE")
    return Path(env).expanduser() if env else Path.home() / ".cache" / "mygpt"


def _sha256(path: Path) -> str:  # PROVIDED — do not edit
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def _fetch(url: str, dest: Path, sha256: str, timeout: float = 30.0) -> None:  # PROVIDED — do not edit
    """Download ``url`` to ``dest`` atomically and verify its SHA-256."""
    if os.environ.get("MYGPT_OFFLINE") == "1":
        raise AssetDownloadError(
            "Asset is not cached; standard tests are offline. Fetch it explicitly with "
            "the module's network-marked command before running reference comparisons."
        )
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_name(dest.name + ".part")
    try:
        with urllib.request.urlopen(url, timeout=timeout) as resp, open(tmp, "wb") as out:
            while True:
                block = resp.read(1 << 16)
                if not block:
                    break
                out.write(block)
    except (urllib.error.URLError, OSError, TimeoutError) as e:
        tmp.unlink(missing_ok=True)
        raise AssetDownloadError(
            f"could not download {url} ({e}). You need a network connection once, so the "
            f"file can be cached at {dest}; after that everything works offline."
        ) from e
    got = _sha256(tmp)
    if got != sha256:
        tmp.unlink(missing_ok=True)
        raise AssetDownloadError(f"SHA-256 mismatch for {url}: expected {sha256}, got {got}. Try again.")
    os.replace(tmp, dest)


def get_gpt2_tokenizer_assets(assets_dir: str | Path | None = None) -> tuple[Path, Path]:  # PROVIDED — do not edit
    """Return ``(encoder_json_path, vocab_bpe_path)``, downloading them if needed.

    Args:
        assets_dir: directory holding (or to receive) ``encoder.json`` and ``vocab.bpe``.
            ``None`` means ``cache_root() / "gpt2"`` (``~/.cache/mygpt/gpt2`` by default).

    A file that is already present with the right SHA-256 is used as is (no network).
    A missing or corrupted file is (re-)downloaded and verified.

    Raises:
        AssetDownloadError: a file is missing and cannot be downloaded.
    """
    folder = Path(assets_dir).expanduser() if assets_dir is not None else cache_root() / "gpt2"
    paths = []
    for name, (url, sha256, _size) in GPT2_TOKENIZER_FILES.items():
        path = folder / name
        if not (path.is_file() and _sha256(path) == sha256):
            _fetch(url, path, sha256)
        paths.append(path)
    return paths[0], paths[1]


# ── Module 09: GPT-2 small weights (PROVIDED) ────────────────────────────────────────────

GPT2_WEIGHTS_REPO = "gpt2"  # redirects to "openai-community/gpt2" on the Hugging Face Hub
GPT2_WEIGHTS_REVISION = "607a30d783dfa663caf39e06633721c8d4cfcd7e"  # repository commit, pinned 2026-10-13
GPT2_WEIGHTS_FILE = "model.safetensors"
GPT2_WEIGHTS_SHA256 = "248dfc3911869ec493c76e65bf2fcf7f615828b0254c12b473182f0f81d3a707"
GPT2_WEIGHTS_SIZE = 548_105_171


def gpt2_weights_cached(assets_dir: str | Path | None = None) -> Path | None:  # PROVIDED — do not edit
    """Return the path of an already-downloaded, verified ``model.safetensors``, else None.

    Never touches the network. Verification is size plus SHA-256 (about half a second for
    548 MB on a laptop).
    """
    folder = Path(assets_dir).expanduser() if assets_dir is not None else cache_root() / "gpt2"
    path = folder / GPT2_WEIGHTS_FILE
    if path.is_file() and path.stat().st_size == GPT2_WEIGHTS_SIZE and _sha256(path) == GPT2_WEIGHTS_SHA256:
        return path
    return None


def get_gpt2_weights(assets_dir: str | Path | None = None) -> Path:  # PROVIDED — do not edit
    """Return the path of GPT-2 small's ``model.safetensors``, downloading it (548 MB) if needed.

    Args:
        assets_dir: directory holding (or to receive) ``model.safetensors``. ``None`` means
            ``cache_root() / "gpt2"`` (``~/.cache/mygpt/gpt2`` by default).

    A cached file with the right size and SHA-256 is used as is (no network). Otherwise
    the file is downloaded from the Hugging Face Hub with ``hf_hub_download`` (pinned
    revision, progress bar shown) and verified.

    Raises:
        AssetDownloadError: the file is missing and cannot be downloaded, or the download
            does not match the recorded SHA-256.
    """
    folder = Path(assets_dir).expanduser() if assets_dir is not None else cache_root() / "gpt2"
    cached = gpt2_weights_cached(folder)
    if cached is not None:
        return cached
    if os.environ.get("MYGPT_OFFLINE") == "1":
        raise AssetDownloadError("GPT-2 weights are not cached; explicit network opt-in is required.")
    try:
        from huggingface_hub import hf_hub_download

        got = Path(
            hf_hub_download(
                repo_id=GPT2_WEIGHTS_REPO,
                filename=GPT2_WEIGHTS_FILE,
                revision=GPT2_WEIGHTS_REVISION,
                local_dir=str(folder),
            )
        )
    except Exception as e:  # network errors come in many types (requests, httpx, OSError, HF errors)
        raise AssetDownloadError(
            f"could not download {GPT2_WEIGHTS_FILE} for '{GPT2_WEIGHTS_REPO}' from the Hugging Face Hub ({e}). "
            f"You need a network connection once (548 MB), so the file can be cached in {folder}; after that "
            f"everything works offline."
        ) from e
    if got.resolve() != (folder / GPT2_WEIGHTS_FILE).resolve():
        os.replace(got, folder / GPT2_WEIGHTS_FILE)
    path = folder / GPT2_WEIGHTS_FILE
    sha = _sha256(path)
    if sha != GPT2_WEIGHTS_SHA256:
        path.unlink(missing_ok=True)
        raise AssetDownloadError(
            f"SHA-256 mismatch for {GPT2_WEIGHTS_FILE}: expected {GPT2_WEIGHTS_SHA256}, got {sha}. Try again."
        )
    return path


# ── Module 16: HellaSwag validation set (PROVIDED) ───────────────────────────────────────
#
# HellaSwag (Zellers et al., 2019) has 10,042 validation examples. build-nanogpt (and llm.c)
# download ``hellaswag_val.jsonl`` from the authors' GitHub repository rowanz/hellaswag, but
# that repository has been blocked on GitHub since 2026-09-14 (a DMCA notice concerning its
# WikiHow-derived text), so the old URL returns 404. The same split is published by the
# first author on the Hugging Face Hub (dataset ``Rowan/hellaswag``) as one Parquet file.
# ``get_hellaswag_val`` downloads that file at a pinned revision (6.3 MB, SHA-256 checked),
# converts it ONCE to the original JSON-lines layout (one example per line, the original key
# order, ``label`` as an int) and caches ``~/.cache/mygpt/hellaswag/hellaswag_val.jsonl``
# (12,246,618 bytes), whose SHA-256 is also checked. Reading Parquet needs ``pyarrow``, which is
# part of the optional ``data`` extra (``uv sync --extra data``); afterwards only the JSONL
# file is used. Checked 2026-10-13: the conversion reproduces build-nanogpt's first example
# (ind 24, "Roof shingle removal") and its published GPT-2 scores (see Module 16).
#
#     from mygpt_support.assets import get_hellaswag_val, hellaswag_val_cached
#     path = get_hellaswag_val()      # downloads + converts once, then offline
#     hellaswag_val_cached()          # the cached Path, or None (never downloads)

HELLASWAG_REPO = "Rowan/hellaswag"
HELLASWAG_REVISION = "218ec52e09a7e7462a5400043bb9a69a41d06b76"  # dataset repository commit, pinned 2026-10-13
HELLASWAG_PARQUET_URL = (
    f"https://huggingface.co/datasets/{HELLASWAG_REPO}/resolve/{HELLASWAG_REVISION}"
    "/data/validation-00000-of-00001.parquet"
)
HELLASWAG_PARQUET_SHA256 = "899813071e1e95efafec90f856e1987d2150fa4d020fc005df6962c259f660cd"
HELLASWAG_VAL_FILE = "hellaswag_val.jsonl"
HELLASWAG_VAL_SHA256 = "dc1be2fa1bef56aab8e92a5be597a617e363b09239fa66822939d7fb7a8da4ec"  # 12,246,618 bytes
HELLASWAG_VAL_N = 10_042
# key order of the original hellaswag_val.jsonl (build-nanogpt hellaswag.py, docstring line 7)
HELLASWAG_KEYS = ("ind", "activity_label", "ctx_a", "ctx_b", "ctx", "split", "split_type", "label", "endings", "source_id")


def _hellaswag_parquet_to_jsonl(parquet_path: Path, dest: Path) -> None:  # PROVIDED — do not edit
    """Rewrite the Hugging Face Parquet file as the original JSON-lines file (atomic)."""
    import json

    try:
        import pyarrow.parquet as pq
    except ImportError as e:
        raise AssetDownloadError(
            "reading the downloaded HellaSwag Parquet file needs pyarrow, from the project's optional `data` extra. "
            "Run `uv sync --extra data` once (or prefix the command with `uv run --extra data`), then try again; "
            "after the one-time conversion only the JSONL file is used."
        ) from e
    rows = pq.read_table(str(parquet_path)).to_pylist()
    tmp = dest.with_name(dest.name + ".part")
    with open(tmp, "w", encoding="utf-8", newline="\n") as f:
        for r in rows:
            r = dict(r, label=int(r["label"]), ind=int(r["ind"]))
            f.write(json.dumps({k: r[k] for k in HELLASWAG_KEYS}) + "\n")
    os.replace(tmp, dest)


def hellaswag_val_cached(assets_dir: str | Path | None = None) -> Path | None:  # PROVIDED — do not edit
    """Return the path of an already-built, verified ``hellaswag_val.jsonl``, else None (never downloads)."""
    folder = Path(assets_dir).expanduser() if assets_dir is not None else cache_root() / "hellaswag"
    path = folder / HELLASWAG_VAL_FILE
    if path.is_file() and _sha256(path) == HELLASWAG_VAL_SHA256:
        return path
    return None


def get_hellaswag_val(assets_dir: str | Path | None = None) -> Path:  # PROVIDED — do not edit
    """Return the path of HellaSwag's validation set as JSON lines, downloading it once if needed.

    Args:
        assets_dir: directory holding (or to receive) the files. ``None`` means
            ``cache_root() / "hellaswag"`` (``~/.cache/mygpt/hellaswag`` by default).

    Each line of the returned file is one example: a dict with keys ``HELLASWAG_KEYS``,
    e.g. ``ctx`` (the context string), ``endings`` (four strings) and ``label`` (0-3).

    Raises:
        AssetDownloadError: no network, a SHA-256 mismatch, or pyarrow missing for the
            one-time conversion.
    """
    folder = Path(assets_dir).expanduser() if assets_dir is not None else cache_root() / "hellaswag"
    cached = hellaswag_val_cached(folder)
    if cached is not None:
        return cached
    parquet = folder / "validation-00000-of-00001.parquet"
    if not (parquet.is_file() and _sha256(parquet) == HELLASWAG_PARQUET_SHA256):
        _fetch(HELLASWAG_PARQUET_URL, parquet, HELLASWAG_PARQUET_SHA256, timeout=60.0)
    path = folder / HELLASWAG_VAL_FILE
    _hellaswag_parquet_to_jsonl(parquet, path)
    sha = _sha256(path)
    if sha != HELLASWAG_VAL_SHA256:
        path.unlink(missing_ok=True)
        raise AssetDownloadError(
            f"SHA-256 mismatch for the converted {HELLASWAG_VAL_FILE}: expected {HELLASWAG_VAL_SHA256}, got {sha}."
        )
    return path
