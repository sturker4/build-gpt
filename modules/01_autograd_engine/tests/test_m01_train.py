"""Module 01, Task 9 — training a classifier with your engine (mygpt/micrograd/train.py).

The expected losses in tests/fixtures/m01_train_golden.json were produced by running the
the notebook's training specification on Karpathy's upstream micrograd engine and nn (commit
pinned in tests/fixtures/PROVENANCE.md), with the provided ``make_moons``. The accuracy
thresholds were set after running BOTH that upstream code and the course's private
reference implementation; both numbers are recorded in PROVENANCE.md.
"""

import json
import random
from pathlib import Path

import pytest

from mygpt.micrograd.data import make_moons
from mygpt_support.testing import learner_attr

GOLDEN = json.loads((Path(__file__).parent / "fixtures" / "m01_train_golden.json").read_text())
LR = 0.3


def names():
    """Fetch Value, MLP, train_classifier, accuracy in dependency order."""
    learner_attr("mygpt.micrograd.engine", "Value", "M01")
    MLP = learner_attr("mygpt.micrograd.nn", "MLP", "M01")
    train = learner_attr("mygpt.micrograd.train", "train_classifier", "M01")
    acc = learner_attr("mygpt.micrograd.train", "accuracy", "M01")
    return MLP, train, acc


def fresh_model(MLP, seed=0):
    random.seed(seed)
    return MLP(2, [16, 16, 1])


def test_train_uses_plain_python_only():
    import importlib
    import re

    names()
    src = Path(importlib.import_module("mygpt.micrograd.train").__file__).read_text(encoding="utf-8")
    bad = re.findall(r"^\s*(?:from|import)\s+(torch|numpy|micrograd|sklearn|jax|scipy)\b", src, flags=re.M)
    assert not bad, f"mygpt/micrograd/train.py imports {sorted(set(bad))}; use your own engine and MLP."


class TestTraining:
    def test_accuracy_hand_example(self):
        MLP, _, accuracy = names()
        m = MLP(1, [1])  # one linear neuron: score = w*x + b
        w, b = m.parameters()
        w.data, b.data = 1.0, 0.0
        X = [[1.0], [-1.0], [2.0], [-3.0], [0.0]]
        y = [1, -1, -1, -1, -1]
        # scores 1, -1, 2, -3, 0 -> predictions +1, -1, +1, -1, -1 (a score of exactly 0 predicts -1)
        # correct: yes, yes, no, yes, yes -> 4/5
        out = accuracy(m, X, y)
        assert isinstance(out, float), f"accuracy should return a float, observed {type(out).__name__}."
        assert abs(out - 0.8) < 1e-12, f"hand example: expected accuracy 0.8, observed {out}."

    def test_zero_steps_and_return_type(self):
        MLP, train, _ = names()
        X, y = make_moons(10, noise=0.1, seed=0)
        m = fresh_model(MLP)
        before = [p.data for p in m.parameters()]
        assert train(m, X, y, steps=0, lr=LR) == [], f"steps=0 should return an empty list."
        assert [p.data for p in m.parameters()] == before, f"steps=0 must not change any parameter."
        losses = train(m, X, y, steps=2, lr=LR)
        assert isinstance(losses, list) and len(losses) == 2, (
            f"steps=2 should return a list of 2 losses, observed {losses!r}."
        )
        assert all(isinstance(v, float) for v in losses), (
            f"each recorded loss should be a Python float (loss.data), observed types {[type(v).__name__ for v in losses]}. "
            f""
        )

    def test_matches_upstream_golden_losses(self):
        MLP, train, _ = names()
        X, y = make_moons(20, noise=0.1, seed=0)
        losses = train(fresh_model(MLP), X, y, steps=5, lr=LR)
        expected = GOLDEN["moons20_seed0_losses_5steps"]
        for k, (got, exp) in enumerate(zip(losses, expected)):
            assert abs(got - exp) < 1e-6 * max(1.0, abs(exp)), (
                f"make_moons(20, 0.1, seed=0), random.seed(0), MLP(2, [16, 16, 1]), lr={LR}: loss at step {k} "
                f"should be {exp:.10f} (upstream micrograd running the same specification), observed {got:.10f}.\n"
                f"  all expected: {[round(v, 6) for v in expected]}\n  all observed: {[round(v, 6) for v in losses]}\n"
                f"Step 0 wrong -> the loss formula or the model; later steps wrong -> the update, the learning rate, "
                f"or missing zero_grad."
            )

    def test_short_run_on_50_moons_learns(self):
        MLP, train, accuracy = names()
        X, y = make_moons(50, noise=0.1, seed=0)
        m = fresh_model(MLP)
        losses = train(m, X, y, steps=10, lr=LR)
        loss0 = GOLDEN["moons50_seed0_10steps"]["upstream_loss0"]
        assert abs(losses[0] - loss0) < 1e-6, (
            f"initial loss on 50 moons should be {loss0:.8f}, observed {losses[0]:.8f}."
        )
        assert losses[-1] < 0.6 * losses[0], (
            f"loss should fall by at least 40% in 10 steps (upstream and reference: 0.929 -> 0.283); observed {losses}. "
            f""
        )
        acc = accuracy(m, X, y)
        assert acc >= 0.80, (
            f"after 10 steps accuracy should be >= 0.80 (upstream and reference: 0.86), observed {acc:.2f}. "
            f""
        )


@pytest.mark.slow
class TestTrainingSlow:
    """Run with:  uv run pytest modules/01_autograd_engine -m slow -q   (about 10–15 s + 45–70 s)."""

    def test_25_steps_reach_90_percent(self):
        MLP, train, accuracy = names()
        X, y = make_moons(100, noise=0.1, seed=0)
        m = fresh_model(MLP)
        train(m, X, y, steps=25, lr=LR)
        acc = accuracy(m, X, y)
        assert acc >= 0.90, (
            f"MLP(2, [16, 16, 1]) after 25 steps at lr={LR} on make_moons(100, 0.1, seed=0) should reach accuracy >= 0.90 "
            f"(upstream micrograd and the reference both reach 0.93), observed {acc:.2f}."
        )

    def test_100_steps_reach_97_percent(self):
        MLP, train, accuracy = names()
        X, y = make_moons(100, noise=0.1, seed=0)
        m = fresh_model(MLP)
        losses = train(m, X, y, steps=100, lr=LR)
        acc = accuracy(m, X, y)
        assert acc >= 0.97, (
            f"after 100 steps accuracy should be >= 0.97 (upstream and reference: 0.99), observed {acc:.2f}; "
            f"final loss {losses[-1]:.4f} (upstream: {GOLDEN['moons100_seed0_100steps']['upstream_final_loss']:.4f}). "
            f""
        )
