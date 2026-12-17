"""Repo-wide pytest configuration (PROVIDED).

Registers no learner-facing logic. Provides a deterministic seed fixture and makes
NotImplementedError failures easy to recognize in test output.
"""
import pytest


@pytest.fixture(autouse=True)
def _seed_everything(request, monkeypatch):
    """Seed torch and numpy before every test so failures are reproducible."""
    import random

    import numpy as np
    import torch

    # Standard tests may use verified caches, but never trigger a first-time download.
    if request.node.get_closest_marker("network") is None:
        monkeypatch.setenv("MYGPT_OFFLINE", "1")
    random.seed(0)
    np.random.seed(0)
    torch.manual_seed(0)
    yield


def pytest_runtest_makereport(item, call):
    """Tag NotImplementedError failures so the summary says 'not yet implemented'."""
    if call.when == "call" and call.excinfo is not None:
        if call.excinfo.errisinstance(NotImplementedError):
            item.user_properties.append(("status", "NOT_IMPLEMENTED_YET"))
