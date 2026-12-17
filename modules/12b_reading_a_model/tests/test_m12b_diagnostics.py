"""Module 12b smoke tests of the PROVIDED mygpt_support/diagnostics.py.

Nothing in Module 12b is graded. These tests only check that the measuring tools measure
what notebook §4–§9 says they do, on toy modules with hand-checkable numbers, so they pass
whatever the state of your own mygpt/ code. They also check the recorded mystery runs
(tests/fixtures/m12b_mysteries.json, see PROVENANCE.md).
"""

from __future__ import annotations

import math

import pytest
import torch
from torch import nn

from mygpt_support import diagnostics as D

FILE = "mygpt_support/diagnostics.py (provided)"


def toy():
    torch.manual_seed(0)
    return nn.Sequential(nn.Linear(3, 4), nn.Tanh(), nn.Linear(4, 2))


def test_watch_records_outputs_and_their_gradients_then_removes_hooks():
    net = toy()
    x = torch.randn(5, 3)
    with D.watch({"lin": net[0], "act": net[1]}) as seen:
        out = net(x)
        out.sum().backward()
    assert torch.allclose(seen["act"], torch.tanh(seen["lin"])), f"watch should hand back each module's output; {FILE}"
    expected = net[2].weight.sum(0).expand(5, 4)        # d(sum of outputs)/d(act) = column sums of W2
    assert torch.allclose(seen["act"].grad, expected), f"watch should keep the gradient at each output; {FILE}"
    assert not net[0]._forward_hooks and not net[1]._forward_hooks, "hooks must be removed when the with block ends"


def test_forward_table_counts_entries_below_minus_three(capsys):
    seen = {"block 0": torch.tensor([1.0, -1.0, 1.0, -1.0]), "fc 0": torch.tensor([-4.0, -3.5, 0.0, 1.0])}
    rows = D.forward_table(seen)
    assert "pct_flat" not in rows[0] and rows[1]["pct_flat"] == pytest.approx(50.0)
    assert rows[0]["mean"] == pytest.approx(0.0) and rows[0]["std"] == pytest.approx(math.sqrt(4 / 3))
    assert "below -3:  50.0%" in capsys.readouterr().out


def test_param_table_ratio_is_grad_std_over_data_std():
    lin = nn.Linear(2, 2, bias=False)
    with torch.no_grad():
        lin.weight.copy_(torch.tensor([[1.0, -1.0], [-1.0, 1.0]]))
    lin.weight.grad = torch.tensor([[0.1, -0.1], [-0.1, 0.1]])
    (row,) = D.param_table(lin)
    assert row["ratio"] == pytest.approx(0.1), f"grad:data should be std(grad) / std(W); {FILE}"


def test_record_updates_log10_ratio_and_frozen_matrix():
    model = nn.Sequential(nn.Linear(2, 2, bias=False), nn.Linear(2, 2, bias=False))
    with torch.no_grad():
        model[0].weight.copy_(torch.tensor([[1.0, -1.0], [-1.0, 1.0]]))

    def step():                                          # moves layer 0 by 1/1000 of itself; layer 1 frozen
        with torch.no_grad():
            model[0].weight.mul_(1 - 1e-3)
        return {"loss": 2.5}

    res = D.record_updates(model, step, 3)
    r0, r1 = res["ratios"]["0.weight"], res["ratios"]["1.weight"]
    assert r0 == pytest.approx([-3.0] * 3, abs=1e-3), f"update of 1/1000 of the weights is log10 -3; observed {r0}"
    assert r1 == [float("-inf")] * 3, "a matrix that never changes has no finite ratio"
    assert res["loss"] == [2.5] * 3
    assert D.mean_ratio(res)["1"] == float("-inf")


def test_summary_table_groups_kinds_and_marks_frozen(capsys):
    names = ["transformer.wte.weight", "transformer.h.0.mlp.c_fc.weight", "transformer.h.1.mlp.c_fc.weight",
             "transformer.h.0.attn.c_proj.weight"]
    res = {"names": names, "loss": [3.0, 1.0],
           "ratios": {names[0]: [-1.0, -2.0], names[1]: [-2.0, -2.0], names[2]: [-4.0, -4.0],
                      names[3]: [float("-inf")] * 2}}
    assert D.kind_of(names[1]) == "mlp.c_fc" and D.short_name(names[1]) == "h0.mlp.c_fc"
    out = D.summary_table({"r": res}, spans=((0, 2),))
    row = out[("r", (0, 2))]
    assert row["wte"] == pytest.approx(-1.5) and row["mlp.c_fc"] == pytest.approx(-3.0)
    assert row["attn.c_proj"] is None and row["wpe"] is None
    assert "none" in capsys.readouterr().out


class _ToyLM(nn.Module):
    def __init__(self):
        super().__init__()
        self.lin = nn.Linear(2, 2)

    def forward(self, x, y):
        out = self.lin(x)
        return out, ((out - y) ** 2).mean()


class _Loader:
    def next_batch(self):
        return torch.ones(4, 2), torch.zeros(4, 2)


def test_standin_step_warmup_and_sgd():
    torch.manual_seed(0)
    m = _ToyLM()
    step = D.standin_step(m, _Loader(), optimizer="sgd", lr=0.1, warmup_steps=2)
    w0 = m.lin.weight.detach().clone()
    outs = [step() for _ in range(3)]
    assert [o["lr"] for o in outs] == pytest.approx([0.05, 0.1, 0.1]), "linear warmup (s + 1) / warmup_steps, then lr"
    assert [o["step"] for o in outs] == [0, 1, 2] and outs[2]["loss"] < outs[0]["loss"]
    assert not torch.equal(w0, m.lin.weight), "the step must update the weights"
    with pytest.raises(ValueError):
        D.standin_step(m, _Loader(), optimizer="lion")


def test_gpt_points_order():
    blk = nn.Module()
    blk.mlp = nn.Module()
    blk.mlp.c_fc = nn.Linear(2, 2)
    fake = nn.Module()
    fake.transformer = nn.ModuleDict({"drop": nn.Dropout(0.0), "h": nn.ModuleList([blk, blk])})
    assert list(D.gpt_points(fake)) == ["embed", "block 0", "block 1", "fc 0", "fc 1"]


def test_text_lines_draws_each_series_and_the_reference_line():
    txt = D.text_lines({"a": [0.0, 1.0, 2.0], "b": [2.0, 1.0, float("nan")]}, hline=-3.0)
    assert "*" in txt and "o" in txt and "-" * 20 in txt and "* a" in txt and "o b" in txt


def test_mystery_fixture(capsys):
    runs = D.load_mysteries()
    assert [r["name"] for r in runs] == ["Reference (healthy)", "Run A", "Run B", "Run C", "Run D", "Run E"]
    for r in runs:
        assert len(r["loss"]) == len(r["grad_norm"]) == 100
        assert list(r["ratios"]) == ["wte", "wpe", "h0", "h1", "h2", "h3"]
    assert abs(runs[0]["loss"][0] - math.log(50304)) < 0.05, "the healthy run starts near ln V"
    D.show_mystery(runs[3])
    out = capsys.readouterr().out
    assert "Run C" in out and "none" in out, "Run C's frozen block shows as 'none'"
