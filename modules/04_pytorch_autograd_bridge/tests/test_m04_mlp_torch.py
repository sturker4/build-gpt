"""Module 04 tests for mygpt/lm_warmup/mlp_torch.py.

Black-box style (2026-11-05): the tests call your classes and functions by their task
names only (Linear, Embedding, Tanh, MLPLM, copy_params_from_manual, train_step,
evaluate), pass arguments by position, feed one output into the next, and check what
comes out. They never read an attribute, a keyword name or a parameter name of your
objects: parameters are reached only through ``.parameters()`` and told apart by shape.

Where the expected values come from (details in tests/fixtures/PROVENANCE.md):
1. PyTorch's built-in layers torch.nn.Linear / torch.nn.Embedding / torch.tanh as ORACLES,
   given the same weights (torch 2.14.0, CPU). Your file may not use them (text scan).
2. YOUR Module 03 manual forward/backward (kind 2) as the oracle for autograd (kind 3):
   same parameters, same batch, so loss and gradients must agree to rounding. Module 03 is
   a hard prerequisite: these tests fail with a message pointing at it if it is missing.
3. Karpathy's makemore part 3 lecture (nn-zero-to-hero 73c3fcc, BatchNorm removed), which
   already trains with PyTorch autograd, re-executed privately for 2000 steps with SGD lr
   0.1 and with AdamW lr 1e-3: per-step losses in tests/fixtures/m04_makemore_golden.json.
4. Statistical bands for initialization, measured on the private reference over 20 seeds.

Learner names are fetched inside each test with ``learner_attr`` so a name you have not
written yet fails with NotImplementedError("... not written yet").
"""

import ast
import importlib
import inspect
import json
import math
import random
import string
import time
from collections import Counter
from pathlib import Path

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from mygpt_support.data import load_names
from mygpt_support.testing import learner_attr

MOD = "mygpt.lm_warmup.mlp_torch"
M03 = "mygpt.lm_warmup.mlp_manual"
GOLDEN = json.loads((Path(__file__).parent / "fixtures" / "m04_makemore_golden.json").read_text())

STOI = {".": 0, **{c: i + 1 for i, c in enumerate(string.ascii_lowercase)}}
# The five parameter shapes of MLPConfig(27), and which Module 03 tensor has each shape. All five differ,
# so a parameter of the model can be matched with Module 03's tensor by its shape alone.
SHAPES_27 = {(27, 10): "C", (30, 200): "W1", (200,): "b1", (200, 27): "W2", (27,): "b2"}


def fn(name):
    return learner_attr(MOD, name, "M04")


def m03(name):
    """Your Module 03 function. Module 03 is a prerequisite of Module 04, not optional."""
    try:
        return learner_attr(M03, name, "M03")
    except (NotImplementedError, ImportError) as e:
        raise NotImplementedError(
            f"Module 04 compares autograd against YOUR Module 03 `{name}` (mygpt/lm_warmup/mlp_manual.py), "
            f"and it is not available ({str(e).rstrip('.')}). Module 03 is a prerequisite: make "
            f"`uv run pytest modules/03_mlp_manual_backprop -q` pass first."
        ) from None


def _fmt(t):
    return f"shape={tuple(t.shape)} dtype={t.dtype}"


def _shapes(module):
    return sorted((tuple(p.shape) for p in module.parameters()), key=lambda s: (len(s), s))


def _by_shape(module, label):
    """Parameters of ``module`` keyed by shape (the shapes must all differ)."""
    params = list(module.parameters())
    out = {tuple(p.shape): p for p in params}
    assert len(out) == len(params), (
        f"{label}: two parameter tensors have the same shape, observed shapes {_shapes(module)}; the tests "
        f"tell parameters apart by shape."
    )
    return out


def _weight_and_bias(lin, label):
    """A Linear's matrix (the 2-D parameter) and its bias vector (the 1-D parameter, or None)."""
    params = list(lin.parameters())
    mats = [p for p in params if p.dim() == 2]
    vecs = [p for p in params if p.dim() == 1]
    assert len(mats) == 1 and len(vecs) <= 1 and len(params) == len(mats) + len(vecs), (
        f"{label}: expected one 2-D weight parameter and at most one 1-D bias parameter; observed parameter "
        f"shapes {[tuple(p.shape) for p in params]}."
    )
    return mats[0], (vecs[0] if vecs else None)


_DATA: dict = {}


def _splits():
    """makemore's split (random.seed(42) shuffle, 80/10/10), built with YOUR Module 03 build_dataset."""
    if "splits" not in _DATA:
        bd = m03("build_dataset")
        words = load_names()
        random.Random(42).shuffle(words)
        n1, n2 = int(0.8 * len(words)), int(0.9 * len(words))
        _DATA["splits"] = (bd(words[:n1], STOI, 3), bd(words[n1:n2], STOI, 3))
    return _DATA["splits"]


def _random_params(seed, dtype=torch.float64, V=27, T=3, E=10, H=200):
    """Generic (not init_params) Module 03-style parameters with sizable values everywhere."""
    g = torch.Generator().manual_seed(seed)
    return {
        "C": torch.randn(V, E, generator=g).to(dtype),
        "W1": (torch.randn(T * E, H, generator=g) * 0.3).to(dtype),
        "b1": (torch.randn(H, generator=g) * 0.5).to(dtype),
        "W2": (torch.randn(H, V, generator=g) * 0.5).to(dtype),
        "b2": (torch.randn(V, generator=g) * 0.5).to(dtype),
    }


def _random_batch(seed, N, V=27, T=3):
    g = torch.Generator().manual_seed(seed)
    return torch.randint(0, V, (N, T), generator=g), torch.randint(0, V, (N,), generator=g)


def _model_from(params, dtype=torch.float32):
    """A fresh MLPLM holding a copy of Module 03-style ``params``, via your copy_params_from_manual."""
    MLPLM, copy = fn("MLPLM"), fn("copy_params_from_manual")
    V, E = params["C"].shape
    TE, H = params["W1"].shape
    model = MLPLM(m03("MLPConfig")(V, TE // E, E, H)).to(dtype)
    copy(model, params)
    return model


def _m03_loss(P, X, Y):
    return m03("forward")(P, X, Y)[0].item()


# ── Rule enforcement ──────────────────────────────────────────────────────────


# Names that may not be reached through torch (as torch.X, torch.nn.X, torch.nn.functional.X, nn.X, F.X, ...).
_FORBIDDEN_TORCH_NAMES = {"Linear", "Embedding", "Sequential", "MultiheadAttention", "Tanh", "linear", "embedding"}
# What may be imported from torch.nn / torch.nn.functional by name.
_ALLOWED_FROM = {"torch.nn": {"Module", "Parameter", "functional"}, "torch.nn.functional": {"cross_entropy"}}


def _library_layer_uses(src):
    """Return a list of human-readable violations: library layers reached through torch in ``src`` (AST-based)."""
    tree = ast.parse(src)
    alias = {}  # local name -> dotted torch path it stands for
    found = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for a in node.names:
                if a.name == "torch" or a.name.startswith("torch."):
                    if a.asname:
                        alias[a.asname] = a.name
                    else:
                        alias[a.name.split(".")[0]] = a.name.split(".")[0]
                    if a.name.startswith("torch.nn.") and a.name not in ("torch.nn.functional",):
                        found.append(f"import {a.name}")
        elif isinstance(node, ast.ImportFrom) and node.module and (
            node.module == "torch" or node.module.startswith("torch.")
        ):
            for a in node.names:
                full = f"{node.module}.{a.name}"
                alias[a.asname or a.name] = full
                allowed = _ALLOWED_FROM.get(node.module)
                if allowed is not None and a.name not in allowed:
                    found.append(f"from {node.module} import {a.name}")
                elif node.module.startswith("torch.nn.") and allowed is None:
                    found.append(f"from {node.module} import {a.name}")
                elif a.name in _FORBIDDEN_TORCH_NAMES:
                    found.append(f"from {node.module} import {a.name}")

    def dotted(n):
        parts = []
        while isinstance(n, ast.Attribute):
            parts.append(n.attr)
            n = n.value
        if isinstance(n, ast.Name) and n.id in alias:
            return ".".join([alias[n.id]] + parts[::-1])
        return None

    for node in ast.walk(tree):
        if isinstance(node, (ast.Attribute, ast.Name)) and not isinstance(getattr(node, "ctx", None), ast.Store):
            path = dotted(node)
            if path is None or not path.startswith("torch"):
                continue
            pieces = path.split(".")
            if pieces[-1] in _FORBIDDEN_TORCH_NAMES or path.startswith("torch.nn.modules"):
                found.append(f"{ast.unparse(node)} (line {node.lineno})")
    return sorted(set(found))


def test_no_library_layers_and_only_mlpconfig_from_module03():
    fn("MLPLM")  # "not written yet" until MLPLM exists
    mod = importlib.import_module(MOD)
    src = inspect.getsource(mod)
    found = _library_layer_uses(src)
    assert not found, (
        f"mygpt/lm_warmup/mlp_torch.py uses PyTorch's ready-made layers: {found}. The linear / embedding / tanh "
        "layers, their functional forms (e.g. F.linear, torch.embedding) and the sequential container are the "
        "referees in these tests; in Module 04 you build your own and compare. From torch.nn import only Module, "
        "Parameter (and functional as F, for F.cross_entropy). From Module 07 on the layers are allowed. notebook §12."
    )
    bad = []
    for node in ast.walk(ast.parse(src)):
        if isinstance(node, ast.ImportFrom) and node.module and node.module.endswith("warmup.mlp_manual"):
            bad += [a.name for a in node.names if a.name != "MLPConfig"]
        if isinstance(node, ast.Import):
            bad += [a.name for a in node.names if a.name.endswith("warmup.mlp_manual")]
    assert not bad, (
        f"mygpt/lm_warmup/mlp_torch.py imports {bad} from your Module 03 file. Only MLPConfig may come from "
        "there: the point of Module 04 is that autograd computes the gradients, not your manual backward. notebook §12."
    )


# ── Task 1: Linear ────────────────────────────────────────────────────────────


class TestLinear:
    def test_parameters_and_shapes(self):
        Linear = fn("Linear")
        lin = Linear(30, 200)
        assert isinstance(lin, nn.Module), f"Linear must subclass nn.Module."
        shapes = _shapes(lin)
        assert shapes == [(200,), (30, 200)], (
            f"Linear(30, 200).parameters(): expected two tensors, a (30, 200) weight [Module 03 layout: "
            f"fan_in x fan_out] and a (200,) bias; observed shapes {shapes}. A tensor that is missing here was "
            f"not registered (see notebook §4 'nn.Module and nn.Parameter'). PyTorch's built-in layer uses "
            f"(fan_out, fan_in); yours must not."
        )
        dts = [p.dtype for p in lin.parameters()]
        assert all(d == torch.float32 for d in dts), f"parameters must be float32, observed {dts}"
        for flag, expected in [(True, [(2,), (3, 2)]), (False, [(3, 2)])]:
            got = _shapes(Linear(3, 2, flag))
            assert got == expected, (
                f"Linear(3, 2, {flag}) (third input = whether the layer has a bias): expected parameter shapes "
                f"{expected}, observed {got}. With the bias switched off the layer has only its weight. "
                f""
            )

    def test_default_init(self):
        torch.manual_seed(0)
        W, b = _weight_and_bias(fn("Linear")(400, 300), "Linear(400, 300)")
        std, mean = W.std().item(), W.mean().item()
        # normal with std 1/sqrt(400) = 0.05 (120,000 samples: sampling error ~0.2%)
        assert 0.0475 <= std <= 0.0525 and abs(mean) < 0.002, (
            f"Linear(400, 300)'s weight should be normal with mean 0 and std 1/sqrt(fan_in) = 0.05; observed "
            f"std {std:.4f}, mean {mean:.4f}."
        )
        assert b is not None and torch.count_nonzero(b) == 0, "the bias must start at zero"

    @pytest.mark.parametrize("bias", [True, False])
    def test_forward_matches_builtin_linear(self, bias):
        torch.manual_seed(1)
        lin = fn("Linear")(5, 4, bias)
        W, b = _weight_and_bias(lin, f"Linear(5, 4, {bias})")
        assert (b is not None) == bias, f"Linear(5, 4, {bias}) should {'' if bias else 'not '}have a bias"
        ref = nn.Linear(5, 4, bias=bias)
        with torch.no_grad():
            W.copy_(torch.randn(5, 4))
            ref.weight.copy_(W.T)  # built-in layout is (fan_out, fan_in): transpose
            if bias:
                b.copy_(torch.randn(4))
                ref.bias.copy_(b)
        for shape in [(7, 5), (2, 3, 5)]:
            x = torch.randn(*shape)
            out, exp = lin(x), ref(x)
            assert out.shape == exp.shape, (
                f"Linear(5, 4, {bias}) on input {shape}: expected output shape {tuple(exp.shape)}, observed "
                f"{tuple(out.shape)}."
            )
            d = (out - exp).abs().max().item()
            assert d < 1e-6, (
                f"your Linear vs the built-in layer holding the transposed weight (bias {bias}, input {shape}): "
                f"max diff {d:.2e} (tolerance 1e-6)."
            )

    def test_gradients_match_builtin_linear(self):
        torch.manual_seed(2)
        lin = fn("Linear")(6, 3)
        W, b = _weight_and_bias(lin, "Linear(6, 3)")
        ref = nn.Linear(6, 3)
        with torch.no_grad():
            W.copy_(torch.randn(6, 3))
            b.copy_(torch.randn(3))
            ref.weight.copy_(W.T)
            ref.bias.copy_(b)
        x1 = torch.randn(8, 6, requires_grad=True)
        x2 = x1.detach().clone().requires_grad_(True)
        G = torch.randn(8, 3)  # a loss whose gradient w.r.t. the output is exactly G
        out = lin(x1)
        assert out.grad_fn is not None, (
            "the output of your Linear has no grad_fn: autograd did not record the forward pass. Do not use "
            "torch.no_grad() or .detach() inside forward. notebook §4."
        )
        (out * G).sum().backward()
        (ref(x2) * G).sum().backward()
        checks = [("weight (6, 3)", W.grad, ref.weight.grad.T), ("bias (3,)", b.grad, ref.bias.grad),
                  ("input x", x1.grad, x2.grad)]
        for name, got, exp in checks:
            assert got is not None, f"{name}: .grad is None after backward()"
            d = (got - exp).abs().max().item()
            assert d < 1e-6, (
                f"gradient w.r.t. {name}: your Linear vs the built-in layer (transposed) differ by {d:.2e}. "
                f""
            )


# ── Task 2: Embedding ─────────────────────────────────────────────────────────


class TestEmbedding:
    def test_parameter_shape_and_init(self):
        Embedding = fn("Embedding")
        e = Embedding(27, 10)
        assert isinstance(e, nn.Module), f"Embedding must subclass nn.Module."
        params = list(e.parameters())
        assert len(params) == 1 and tuple(params[0].shape) == (27, 10) and params[0].dtype == torch.float32, (
            f"Embedding(27, 10).parameters(): expected exactly one (27, 10) float32 table; observed "
            f"{[_fmt(p) for p in params]}."
        )
        torch.manual_seed(0)
        (table,) = list(Embedding(1000, 50).parameters())
        std, mean = table.std().item(), table.mean().item()
        assert 0.98 <= std <= 1.02 and abs(mean) < 0.02, (
            f"the table should start standard normal (mean 0, std 1); observed mean {mean:.4f}, std {std:.4f}"
        )

    def test_forward_matches_builtin_embedding(self):
        torch.manual_seed(3)
        e = fn("Embedding")(9, 4)
        (table,) = list(e.parameters())
        ref = nn.Embedding(9, 4)
        with torch.no_grad():
            ref.weight.copy_(table)  # same layout (num_embeddings, embedding_dim): no transpose
        for idx in [torch.tensor([3, 0, 8, 3]), torch.randint(0, 9, (5, 3))]:
            out, exp = e(idx), ref(idx)
            assert out.shape == exp.shape and torch.equal(out, exp), (
                f"Embedding(9, 4) on ids of shape {tuple(idx.shape)}: expected shape {tuple(exp.shape)} equal to "
                f"the built-in layer holding the same table; observed shape {tuple(out.shape)}. "
                f""
            )

    def test_gradients_accumulate_like_builtin(self):
        # id 2 appears three times: its row's gradient is the SUM of three rows (Module 03's scatter-add,
        # now done by autograd). Rows 3 and 5 are never looked up: their gradient is 0.
        torch.manual_seed(4)
        e = fn("Embedding")(6, 3)
        (table,) = list(e.parameters())
        ref = nn.Embedding(6, 3)
        with torch.no_grad():
            ref.weight.copy_(table)
        idx = torch.tensor([[2, 2, 0], [1, 2, 4]])
        G = torch.randn(2, 3, 3)
        (e(idx) * G).sum().backward()
        (ref(idx) * G).sum().backward()
        assert table.grad is not None, "the table's .grad is None after backward()"
        d = (table.grad - ref.weight.grad).abs().max().item()
        assert d < 1e-6, f"Embedding gradient vs the built-in layer differs by {d:.2e}."
        assert torch.count_nonzero(table.grad[5]) == 0 and torch.count_nonzero(table.grad[3]) == 0


# ── Task 3: Tanh ──────────────────────────────────────────────────────────────


class TestTanh:
    def test_tanh_module(self):
        act = fn("Tanh")()
        assert isinstance(act, nn.Module), "Tanh must subclass nn.Module"
        assert len(list(act.parameters())) == 0, "Tanh has no parameters"
        z = torch.tensor([[0.0, 1.0], [-2.65, 5.0]], requires_grad=True)
        h = act(z)
        assert torch.allclose(h, torch.tanh(z), atol=1e-7), f"Tanh()(z) should equal torch.tanh(z); observed {h}"
        h.sum().backward()
        exp = 1 - torch.tanh(z.detach()) ** 2
        assert torch.allclose(z.grad, exp, atol=1e-6), (
            f"autograd through your Tanh should give 1 - tanh(z)^2 = {exp.tolist()}; observed {z.grad.tolist()}"
        )


# ── Task 4: MLPLM ─────────────────────────────────────────────────────────────


class TestMLPLM:
    def test_built_from_your_layers_with_module03_shapes(self):
        MLPLM, Linear, Embedding, Tanh = fn("MLPLM"), fn("Linear"), fn("Embedding"), fn("Tanh")
        model = MLPLM(m03("MLPConfig")(27))
        assert isinstance(model, nn.Module), "MLPLM must subclass nn.Module"
        kinds = Counter()
        for sub in model.modules():
            for cls in (Embedding, Linear, Tanh):
                if isinstance(sub, cls):
                    kinds[cls.__name__] += 1
        expected = {"Embedding": 1, "Linear": 2, "Tanh": 1}
        assert dict(kinds) == expected, (
            f"MLPLM should be built from your own layers: one Embedding, two Linears, one Tanh; observed "
            f"{dict(kinds)} among model.modules(). A layer that is missing here was not registered (kept in a "
            f"plain list or dict, or created inside forward)."
        )
        shapes = _shapes(model)
        exp = sorted(SHAPES_27, key=lambda s: (len(s), s))
        assert shapes == exp, (
            f"MLPLM(MLPConfig(27)).parameters() should be five tensors of shapes {exp}; observed {shapes}. "
            f""
        )
        n = sum(p.numel() for p in model.parameters())
        assert n == 11_897, f"MLPConfig(27) has 27*10 + 30*200 + 200 + 200*27 + 27 = 11,897 parameters; observed {n}"

    def test_parameter_count_other_config(self):
        model = fn("MLPLM")(m03("MLPConfig")(5, 2, 4, 7))
        # 5*4 + (2*4)*7 + 7 + 7*5 + 5 = 20 + 56 + 7 + 35 + 5 = 123
        n = sum(p.numel() for p in model.parameters())
        assert n == 123, (
            f"MLPConfig(vocab 5, block 2, embedding 4, hidden 7) has 123 parameters; observed {n} (shapes "
            f"{_shapes(model)}). Read every size from cfg."
        )

    def test_init_distributions(self):
        torch.manual_seed(0)
        model = fn("MLPLM")(m03("MLPConfig")(27))
        P = _by_shape(model, "MLPLM(MLPConfig(27))")
        assert all(p.requires_grad for p in P.values()), (
            "after initialization every parameter must still require grad: change values in place with "
            f"recording off, do not replace them with plain tensors."
        )
        # target std; bands measured on the reference over seeds 0..19 with margin (PROVENANCE.md)
        bands = {
            (27, 10): ("embedding table (Module 03's C)", 1.0, 0.80, 1.20),
            (30, 200): ("hidden weight (Module 03's W1)", (5 / 3) / math.sqrt(30), 0.285, 0.325),
            (200,): ("hidden bias (Module 03's b1)", 0.01, 0.0080, 0.0120),
            (200, 27): ("output weight (Module 03's W2)", 0.01, 0.0093, 0.0107),
        }
        for shape, (what, target, lo, hi) in bands.items():
            assert shape in P, f"no parameter of shape {shape}; observed {_shapes(model)}"
            s = P[shape].std().item()
            assert lo <= s <= hi, (
                f"the {shape} parameter, the {what}, should have Module 03's init spread, std {target:.4f}; "
                f"observed std {s:.4f}, allowed band [{lo}, {hi}]. Your Linear's default spread is "
                f"1/sqrt(fan_in). See notebook §12."
            )
        assert torch.count_nonzero(P[(27,)]) == 0, "the (27,) output bias (Module 03's b2) must start at zero"

    def test_forward_shapes_and_loss(self):
        model = fn("MLPLM")(m03("MLPConfig")(27))
        X, Y = _random_batch(5, 8)
        out = model(X, Y)
        assert isinstance(out, tuple) and len(out) == 2, f"model(X, Y) must return (logits, loss); observed {type(out)}"
        logits, loss = out
        assert tuple(logits.shape) == (8, 27), f"logits for 8 contexts: expected (8, 27), observed {_fmt(logits)}"
        assert loss is not None and loss.shape == (), f"loss must be a 0-D tensor when Y is given; observed {loss!r}"
        exp = F.cross_entropy(logits.detach(), Y).item()
        assert abs(loss.item() - exp) < 1e-6, f"loss {loss.item():.6f} vs F.cross_entropy(logits, Y) {exp:.6f}"
        assert loss.grad_fn is not None, "the loss has no grad_fn: autograd did not record the forward pass"
        out2 = model(X)
        assert isinstance(out2, tuple) and len(out2) == 2, "model(X) without targets must also return a pair"
        logits2, loss2 = out2
        assert loss2 is None and torch.allclose(logits2, logits), "model(X) without targets must return (logits, None)"

    def test_initial_loss_near_log27(self):
        torch.manual_seed(0)
        model = fn("MLPLM")(m03("MLPConfig")(27))
        X, Y = _random_batch(6, 2000)
        _, loss = model(X, Y)
        # an output weight with std 0.01 makes every logit tiny, so the loss starts near -log(1/27) = log 27
        assert abs(loss.item() - math.log(27)) < 0.05, (
            f"loss at initialization should be close to log 27 = 3.2958 (all characters about equally likely); "
            f"observed {loss.item():.4f}. Check the output layer's init spread."
        )


# ── Task 5: copy_params_from_manual, and kind 2 == kind 3 ─────────────────────


class TestAgreement:
    def test_copy_makes_model_agree_with_module03_forward(self):
        MLPLM, copy = fn("MLPLM"), fn("copy_params_from_manual")
        model = MLPLM(m03("MLPConfig")(27))
        P = _random_params(0, torch.float32)
        X, Y = _random_batch(1, 64)
        ret = copy(model, P)
        assert ret is None, "copy_params_from_manual returns None (it changes the model in place)"
        with torch.no_grad():
            got = model(X, Y)[1].item()
        exp = _m03_loss(P, X, Y)
        assert abs(got - exp) < 1e-5, (
            f"after copy_params_from_manual(model, params) the model's loss on a batch is {got:.6f}, but your "
            f"Module 03 forward with the same params gives {exp:.6f}. Each Module 03 tensor must end up in the "
            f"layer that plays its role."
        )

    def test_optimizer_built_before_copy_still_trains_the_model(self):
        MLPLM, copy = fn("MLPLM"), fn("copy_params_from_manual")
        model = MLPLM(m03("MLPConfig")(27))
        opt = torch.optim.SGD(model.parameters(), lr=0.1)  # created BEFORE the copy
        P = _random_params(2, torch.float32)
        X, Y = _random_batch(3, 32)
        copy(model, P)
        twin = _model_from(P)
        opt_twin = torch.optim.SGD(twin.parameters(), lr=0.1)  # created AFTER the copy
        for m, o in [(model, opt), (twin, opt_twin)]:
            o.zero_grad()
            m(X, Y)[1].backward()
            o.step()
        with torch.no_grad():
            d = (model(X)[0] - twin(X)[0]).abs().max().item()
        assert d < 1e-6, (
            "one SGD step with an optimizer created BEFORE copy_params_from_manual should move the model exactly "
            f"like an optimizer created after it; the outputs differ by {d:.2e}. The copy replaced (some of) the "
            "model's parameter objects, so the earlier optimizer still updates the old ones. Write the values "
            f"into the existing parameters."
        )

    def test_no_shared_memory_with_params(self):
        P = _random_params(4, torch.float32)
        model = _model_from(P)
        X, _ = _random_batch(5, 16)
        with torch.no_grad():
            before = model(X)[0].clone()
            for t in P.values():
                t += 1.0
            after = model(X)[0]
        assert torch.equal(before, after), (
            "changing the Module 03 params dict after the copy changed the model's output: model and dict share "
            f"memory. Copy the values."
        )

    def test_copy_keeps_model_dtype(self):
        MLPLM, copy = fn("MLPLM"), fn("copy_params_from_manual")
        model = MLPLM(m03("MLPConfig")(27)).double()
        P = _random_params(1, torch.float32)
        copy(model, P)
        dt = sorted({str(p.dtype) for p in model.parameters()})
        assert dt == ["torch.float64"], f"a float64 model must stay float64 after copying float32 values; observed {dt}"
        X, Y = _random_batch(2, 32)
        with torch.no_grad():
            got = model(X, Y)[1].item()
        exp = _m03_loss({k: v.double() for k, v in P.items()}, X, Y)
        assert abs(got - exp) < 1e-10, (
            f"float64 model after copying float32 params: loss {got:.12f} vs your Module 03 forward on the same "
            f"values in float64 {exp:.12f}."
        )

    def _agreement(self, P, X, Y, atol, label):
        model = _model_from(P, P["C"].dtype)
        loss3, cache = m03("forward")(P, X, Y)
        G = m03("backward")(P, cache, Y)
        _, loss = model(X, Y)
        loss.backward()
        dl = abs(loss.item() - loss3.item())
        assert dl <= atol, (
            f"{label}: model loss {loss.item():.10f} vs your Module 03 forward {loss3.item():.10f} (diff {dl:.2e}, "
            f"tolerance {atol:.0e}). Same parameters, same batch: the forward passes must agree. "
            f""
        )
        params = _by_shape(model, label)
        report, bad = [], []
        for shape, k in SHAPES_27.items():
            p = params.get(shape)
            if p is None or p.grad is None:
                bad.append(k)
                report.append(f"  {str(shape):10s} <- {k}: {'missing' if p is None else '.grad is None'}")
                continue
            d = (p.grad - G[k]).abs().max().item()
            report.append(f"  {str(shape):10s} vs Module 03 d{k}: maxdiff {d:.2e}")
            if not d <= atol:
                bad.append(k)
        assert not bad, (
            f"{label}: autograd's gradients (kind 3) differ from your Module 03 manual backward (kind 2), "
            f"tolerance {atol:.0e}, for {bad}:\n" + "\n".join(report) + f"\n"
        )

    def test_kind2_equals_kind3_float32_real_data(self):
        fn("MLPLM"), fn("copy_params_from_manual")
        (Xtr, Ytr), _ = _splits()
        P = m03("init_params")(m03("MLPConfig")(27), torch.Generator().manual_seed(2147483647))
        ix = torch.randint(0, Xtr.shape[0], (32,), generator=torch.Generator().manual_seed(15))
        self._agreement(P, Xtr[ix], Ytr[ix], 1e-6, "float32, init_params, batch of 32 from the training split")

    def test_kind2_equals_kind3_float64(self):
        fn("MLPLM"), fn("copy_params_from_manual")
        P = _random_params(13, torch.float64)
        X, Y = _random_batch(14, 32)
        self._agreement(P, X, Y, 1e-10, "float64, generic random parameters, N = 32")


# ── Task 6: train_step ────────────────────────────────────────────────────────


class TestTrainStep:
    def test_returns_loss_before_update_and_sets_train_mode(self):
        train_step = fn("train_step")
        model = _model_from(_random_params(2, torch.float32))
        X, Y = _random_batch(3, 16)
        with torch.no_grad():
            expected = model(X, Y)[1].item()
        before = [p.detach().clone() for p in model.parameters()]
        model.eval()
        out = train_step(model, X, Y, torch.optim.SGD(model.parameters(), lr=0.1))
        assert isinstance(out, float), f"train_step must return a Python float; observed {type(out)}"
        assert abs(out - expected) < 1e-6, (
            f"train_step should return the loss BEFORE the update, {expected:.6f}; observed {out:.6f}. "
            f""
        )
        assert model.training, f"train_step must leave the model in training mode."
        changed = [tuple(p.shape) for p, b in zip(model.parameters(), before) if not torch.equal(p.detach(), b)]
        assert len(changed) == 5, f"after one SGD step every parameter should change; changed only {changed}"

    def test_sgd_step_is_p_minus_lr_grad(self):
        train_step = fn("train_step")
        model = _model_from(_random_params(4, torch.float32))
        X, Y = _random_batch(5, 32)
        before = [p.detach().clone() for p in model.parameters()]
        train_step(model, X, Y, torch.optim.SGD(model.parameters(), lr=0.1))
        for p, b in zip(model.parameters(), before):
            shape = tuple(p.shape)
            assert p.grad is not None, (
                f"the {shape} parameter has .grad None after train_step: either no backward pass ran, or the "
                f"gradients were cleared AFTER the update. Clear them at the start."
            )
            d = (p.detach() - (b - 0.1 * p.grad)).abs().max().item()
            assert d < 1e-7, (
                f"{shape} parameter: after SGD(lr=0.1).step() it should be old - 0.1 * grad (to float32 "
                f"rounding); max diff {d:.2e}."
            )

    def test_sgd_step_equals_module03_manual_update_float64(self):
        train_step = fn("train_step")
        P = _random_params(6, torch.float64)
        model = _model_from(P, torch.float64)
        X, Y = _random_batch(7, 32)
        loss3, cache = m03("forward")(P, X, Y)
        G = m03("backward")(P, cache, Y)
        train_step(model, X, Y, torch.optim.SGD(model.parameters(), lr=0.1))
        params = _by_shape(model, "MLPLM(MLPConfig(27))")
        for shape, k in SHAPES_27.items():
            d = (params[shape].detach() - (P[k] - 0.1 * G[k])).abs().max().item()
            assert d < 1e-12, (
                f"{shape} parameter: one SGD(lr=0.1) step should equal Module 03's manual update {k} - 0.1 * d{k} "
                f"(float64); max diff {d:.2e}."
            )

    def test_clears_old_gradients(self):
        train_step = fn("train_step")
        P = _random_params(8, torch.float32)
        model, fresh = _model_from(P), _model_from(P)
        X, Y = _random_batch(9, 16)
        opt = torch.optim.SGD(model.parameters(), lr=0.0)  # lr 0: parameters stay put, grads are comparable
        train_step(model, X, Y, opt)
        train_step(model, X, Y, opt)
        fresh(X, Y)[1].backward()
        for p, q in zip(model.parameters(), fresh.parameters()):
            ratio = (p.grad.norm() / q.grad.norm()).item()
            assert torch.allclose(p.grad, q.grad, atol=1e-6), (
                f"after two train_steps on the same batch (lr 0), the {tuple(p.shape)} parameter's .grad is "
                f"{ratio:.2f} x the single-step gradient (expected 1.00). Gradients ACCUMULATE in .grad "
                f"(Module 01); clear them every step."
            )

    def test_teaching_grad_accumulates_without_zero_grad(self):
        # Not a test of your code's logic: a demonstration that .grad accumulates exactly like Module 01.
        model = _model_from(_random_params(10, torch.float64), torch.float64)
        X, Y = _random_batch(11, 8)
        model(X, Y)[1].backward()
        first = [p.grad.clone() for p in model.parameters()]
        model(X, Y)[1].backward()  # no zero_grad in between
        assert all(torch.allclose(p.grad, 2 * g, atol=1e-12) for p, g in zip(model.parameters(), first)), (
            "two backward() calls without clearing should leave exactly twice the gradient in .grad"
        )

    def test_teaching_inplace_update_of_a_leaf_needs_no_grad(self):
        # notebook §9 Predict Q1: updating a parameter in place while autograd is recording is an error.
        p = next(fn("Linear")(3, 2).parameters())
        with pytest.raises(RuntimeError, match="leaf Variable that requires grad"):
            p -= 0.1
        with torch.no_grad():
            p -= 0.1  # fine: nothing is recorded inside no_grad
        assert isinstance(p, nn.Parameter) and p.requires_grad

    @pytest.mark.parametrize("which", ["sgd_lr0.1", "adamw_lr1e-3"])
    def test_matches_makemore_first_10_steps(self, which):
        # makemore part 3 (BatchNorm removed) trains with autograd and the same init/batches; upstream also
        # draws b2 = randn(27) * 0 from the generator, so we make the same throwaway draw before training.
        train_step = fn("train_step")
        (Xtr, Ytr), _ = _splits()
        g = torch.Generator().manual_seed(2147483647)
        P = m03("init_params")(m03("MLPConfig")(27), g)
        torch.randn(27, generator=g)
        model = _model_from(P)
        opt = (torch.optim.SGD(model.parameters(), lr=0.1) if which.startswith("sgd")
               else torch.optim.AdamW(model.parameters(), lr=1e-3))
        losses = []
        for _ in range(10):
            ix = torch.randint(0, Xtr.shape[0], (32,), generator=g)
            losses.append(train_step(model, Xtr[ix], Ytr[ix], opt))
        exp = GOLDEN[f"{which}_first10"]
        diffs = [abs(a - b) for a, b in zip(losses, exp)]
        assert max(diffs) < 1e-4, (
            f"first 10 minibatch losses with {which} vs makemore (same init, same batches):\n"
            f"  expected {[round(x, 5) for x in exp]}\n  observed {[round(x, 5) for x in losses]}\n"
            f"Step 0 wrong: forward or copy. Step 0 right, step 1 wrong: the order inside a step. "
            f""
        )


# ── Task 7: evaluate ──────────────────────────────────────────────────────────


class TestEvaluate:
    def test_value_and_eval_mode(self):
        evaluate = fn("evaluate")
        model = _model_from(_random_params(12, torch.float32))
        X, Y = _random_batch(13, 64)
        with torch.no_grad():
            expected = F.cross_entropy(model(X)[0], Y).item()
        model.train()
        before = [p.detach().clone() for p in model.parameters()]
        v = evaluate(model, X, Y)
        assert isinstance(v, float), f"evaluate must return a Python float; observed {type(v)}"
        assert abs(v - expected) < 1e-6, f"evaluate returned {v:.6f}; mean cross-entropy is {expected:.6f}"
        assert not model.training, f"evaluate must leave the model in evaluation mode."
        assert all(torch.equal(p.detach(), b) for p, b in zip(model.parameters(), before)), (
            "evaluate changed a parameter"
        )

    def test_no_graph_and_no_grad(self):
        evaluate, Linear = fn("evaluate"), fn("Linear")
        model = _model_from(_random_params(14, torch.float32))
        X, Y = _random_batch(15, 32)
        seen = []
        handles = [m.register_forward_hook(lambda mod, inp, out: seen.append((torch.is_grad_enabled(), out.requires_grad)))
                   for m in model.modules() if isinstance(m, Linear)]
        try:
            evaluate(model, X, Y)
        finally:
            for h in handles:
                h.remove()
        assert seen, "evaluate did not run the model's forward pass (no Linear layer of the model was called)"
        assert all(s == (False, False) for s in seen), (
            f"during evaluate's forward pass (grad mode, output.requires_grad) per Linear layer was {seen}; both "
            f"must be False, so that no graph is built."
        )
        assert all(p.grad is None for p in model.parameters()), "evaluate must not create or change any .grad"
        assert torch.is_grad_enabled(), f"grad mode must be back on after evaluate."


# ── Task 8: training end to end ───────────────────────────────────────────────


def _train(model, opt, steps, seed):
    train_step = fn("train_step")
    (Xtr, Ytr), _ = _splits()
    g = torch.Generator().manual_seed(seed)
    losses = []
    for _ in range(steps):
        ix = torch.randint(0, Xtr.shape[0], (32,), generator=g)
        losses.append(train_step(model, Xtr[ix], Ytr[ix], opt))
    return losses


class TestTraining:
    def test_sgd_2000_steps(self):
        MLPLM, evaluate = fn("MLPLM"), fn("evaluate")
        _, (Xdev, Ydev) = _splits()
        torch.manual_seed(0)
        model = MLPLM(m03("MLPConfig")(27))
        t0 = time.perf_counter()
        losses = _train(model, torch.optim.SGD(model.parameters(), lr=0.1), 2000, 1)
        elapsed = time.perf_counter() - t0
        dev = evaluate(model, Xdev, Ydev)
        assert dev < 2.45, (
            f"dev loss after 2000 SGD steps (lr 0.1, batch 32, your MLPLM init, torch.manual_seed(0), batch "
            f"generator seed 1) should be < 2.45 (reference 2.363; makemore with its own init 2.357); observed "
            f"{dev:.4f}. Training loss every 500 steps: {[round(x, 3) for x in losses[::500]]}. "
            f""
        )
        assert elapsed < 8, f"2000 steps took {elapsed:.1f} s (reference about 0.4 s)"

    def test_adamw_2000_steps(self):
        MLPLM, evaluate = fn("MLPLM"), fn("evaluate")
        _, (Xdev, Ydev) = _splits()
        torch.manual_seed(0)
        model = MLPLM(m03("MLPConfig")(27))
        losses = _train(model, torch.optim.AdamW(model.parameters(), lr=1e-3), 2000, 1)
        dev = evaluate(model, Xdev, Ydev)
        assert dev < 2.40, (
            f"dev loss after 2000 AdamW steps (lr 1e-3, batch 32, same seeds) should be < 2.40 (reference 2.326; "
            f"makemore code with AdamW 2.320); observed {dev:.4f}. Training loss every 500 steps: "
            f"{[round(x, 3) for x in losses[::500]]}."
        )

    def test_state_dict_round_trip(self):
        MLPLM, evaluate = fn("MLPLM"), fn("evaluate")
        _, (Xdev, Ydev) = _splits()
        torch.manual_seed(1)
        model = MLPLM(m03("MLPConfig")(27))
        _train(model, torch.optim.SGD(model.parameters(), lr=0.1), 50, 2)
        other = MLPLM(m03("MLPConfig")(27))
        other.load_state_dict(model.state_dict())
        a, b = evaluate(model, Xdev, Ydev), evaluate(other, Xdev, Ydev)
        assert a == b, f"a model loaded from another's state_dict must give the same dev loss: {a} vs {b}"
