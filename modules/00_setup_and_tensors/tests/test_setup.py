"""Module 00 — environment sanity checks (no learner code involved).

If anything here fails, the problem is your installation, not your implementation:
re-run ``uv sync`` from the repository root and read notebook §"Setup".
"""

import importlib

import torch


def test_torch_imports_and_version():
    major, minor = (int(p) for p in torch.__version__.split("+")[0].split(".")[:2])
    assert (major, minor) >= (2, 8), (
        f"Expected torch >= 2.8 (pyproject.toml), found {torch.__version__}. "
        "Run `uv sync` from the repository root."
    )


def test_cpu_tensor_arithmetic_works():
    a = torch.tensor([1.0, 2.0, 3.0])
    b = a * 2 + 1
    assert b.tolist() == [3.0, 5.0, 7.0], f"basic tensor arithmetic gave {b.tolist()}"


def test_learner_package_is_importable():
    mod = importlib.import_module("mygpt.foundations.tensors")
    for name in ("CharVocab", "one_hot", "softmax", "cross_entropy", "get_batch"):
        assert hasattr(mod, name), (
            f"mygpt/foundations/tensors.py has no attribute {name!r}. The names in this "
            "file are FROZEN; do not rename or delete them."
        )


def test_tinyshakespeare_is_vendored():
    from mygpt_support.data import load_tinyshakespeare

    text = load_tinyshakespeare()
    assert len(text) == 1_115_394, (
        f"tinyshakespeare.txt has {len(text)} characters, expected 1,115,394. "
        "The vendored file may be truncated or modified."
    )
    assert text.startswith("First Citizen:")
