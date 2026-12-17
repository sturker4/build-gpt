"""Test helper (PROVIDED): fetch a learner-defined name with a friendly message if missing.

Learner files contain only a contract (in the module docstring); the learner writes the
functions and classes themselves. Tests use ``learner_attr`` so that a name that has not
been written yet fails with NotImplementedError("not written yet") instead of an
ImportError that hides every other test in the file.
"""

from __future__ import annotations

import importlib


def learner_attr(module_path: str, name: str, module_tag: str):  # PROVIDED — do not edit
    """Return ``name`` from ``module_path`` or raise NotImplementedError with guidance.

    Args:
        module_path: e.g. ``"mygpt.foundations.tensors"``.
        name: the function or class name the contract asks for.
        module_tag: e.g. ``"M01"``, used in the message.
    """
    mod = importlib.import_module(module_path)
    try:
        return getattr(mod, name)
    except AttributeError:
        file = module_path.replace(".", "/") + ".py"
        raise NotImplementedError(
            f"{module_tag}: `{name}` is not written yet. Define it in {file} following the "
            f"contract in that file's docstring."
        ) from None
