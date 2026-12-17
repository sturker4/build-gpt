"""Module 01, Tasks 6–8 — Neuron, Layer, MLP, then Module/parameters() (mygpt/micrograd/nn.py).

  Task 6 TestNeuron        Neuron: .w, .b, __call__ (no parameters() needed yet)
  Task 7 TestLayerAndMLP   Layer (.neurons) and MLP (.layers), forward only
  Task 8 TestParameters    Module base class, parameters(), zero_grad()

Expected values: parameter counts by hand ((nin + 1) * nout per layer); initial weights by
replaying Python's ``random`` with the same seed (the contract fixes the draw order);
outputs and gradients of a whole MLP against a matrix version of the same network in
``torch`` (torch 2.14.0, float64), written straight from the notebook's equations.
"""

import random

import pytest
import torch

from mygpt_support.testing import learner_attr



def nn_attr(name):
    # Value first: nn.py imports it, so a missing Value must say so clearly.
    learner_attr("mygpt.micrograd.engine", "Value", "M01")
    return learner_attr("mygpt.micrograd.nn", name, "M01")


def value_cls():
    return learner_attr("mygpt.micrograd.engine", "Value", "M01")


def _values(numbers):
    """Provide the Value-only inputs required by the revised course contract."""
    Value = value_cls()
    return [Value(number) for number in numbers]


def _datas(params):
    return [p.data for p in params]


def _attr_params(model):
    """Weights and biases read through the attributes .layers/.neurons/.w/.b, in contract order."""
    out = []
    for layer in model.layers:
        for n in layer.neurons:
            out += list(n.w) + [n.b]
    return out


def _torch_mlp(model, sizes, X):
    """Matrix replica of an MLP built from its attributes; returns (outputs, Ws, bs)."""
    Ws, bs = [], []
    for layer in model.layers:
        Ws.append(torch.tensor([[w.data for w in n.w] for n in layer.neurons], dtype=torch.float64, requires_grad=True))
        bs.append(torch.tensor([n.b.data for n in layer.neurons], dtype=torch.float64, requires_grad=True))
    h = torch.tensor(X, dtype=torch.float64)
    for l, (W, b) in enumerate(zip(Ws, bs)):
        h = h @ W.T + b
        if l < len(Ws) - 1:
            h = torch.relu(h)
    return h, Ws, bs


def test_nn_uses_plain_python_only():
    import importlib
    import re
    from pathlib import Path

    learner_attr("mygpt.micrograd.engine", "Value", "M01")
    src = Path(importlib.import_module("mygpt.micrograd.nn").__file__).read_text(encoding="utf-8")
    bad = re.findall(r"^\s*(?:from|import)\s+(torch|numpy|micrograd|sklearn|jax|scipy)\b", src, flags=re.M)
    assert not bad, f"mygpt/micrograd/nn.py imports {sorted(set(bad))}; use plain Python, `random`, and your Value."


# ── Task 6: Neuron ────────────────────────────────────────────────────────────


class TestNeuron:
    def test_weights_and_bias_attributes(self):
        Neuron, Value = nn_attr("Neuron"), value_cls()
        random.seed(123)
        n = Neuron(3)
        random.seed(123)
        expected_w = [random.uniform(-1, 1) for _ in range(3)]
        assert isinstance(getattr(n, "w", None), list) and len(n.w) == 3, (
            f"Neuron(3).w should be a list of 3 Values, observed {getattr(n, 'w', None)!r}."
        )
        assert all(isinstance(w, Value) for w in n.w), f"every weight in .w must be a Value."
        assert isinstance(getattr(n, "b", None), Value), (
            f"Neuron(3).b should be a Value, observed {getattr(n, 'b', None)!r}."
        )
        assert _datas(n.w) == expected_w and n.b.data == 0.0, (
            f"Neuron(3) after random.seed(123): .w should hold three random.uniform(-1, 1) draws in order and "
            f".b should be 0.0 (no draw).\n  expected w {expected_w}, b 0.0\n  observed w {_datas(n.w)}, b {n.b.data}\n"
            f""
        )

    def test_forward_relu_and_linear(self):
        Neuron = nn_attr("Neuron")
        n = Neuron(2)
        n.w[0].data, n.w[1].data, n.b.data = 0.5, -2.0, 0.25
        # 0.5*1.0 + (-2.0)*3.0 + 0.25 = -5.25
        out = n(_values([1.0, 3.0]))
        assert out.data == 0.0, f"ReLU neuron with pre-activation -5.25 should output 0.0, observed {out.data}."
        out = n(_values([4.0, 0.5]))  # 2.0 - 1.0 + 0.25 = 1.25
        assert abs(out.data - 1.25) < 1e-12, (
            f"ReLU neuron with pre-activation 1.25 should output 1.25, observed {out.data}."
        )
        lin = Neuron(2, nonlin=False)
        lin.w[0].data, lin.w[1].data, lin.b.data = 0.5, -2.0, 0.25
        out = lin(_values([1.0, 3.0]))
        assert abs(out.data + 5.25) < 1e-12, (
            f"Neuron(2, nonlin=False) is linear: expected -5.25, observed {out.data}."
        )

    def test_accepts_values_as_inputs(self):
        Neuron, Value = nn_attr("Neuron"), value_cls()
        n = Neuron(2, nonlin=False)
        n.w[0].data, n.w[1].data, n.b.data = 0.5, -2.0, 0.25
        x = [Value(1.0), Value(3.0)]
        out = n(x)
        assert isinstance(out, Value) and abs(out.data + 5.25) < 1e-12, (
            f"a neuron fed Values (as the next layer will be) should give the Value -5.25, observed {out!r}. "
            f""
        )
        out.backward()
        assert (x[0].grad, x[1].grad) == (0.5, -2.0), (
            f"d(out)/d(x_i) should be w_i = (0.5, -2.0), observed ({x[0].grad}, {x[1].grad})."
        )

    def test_gradient_flows_to_weights_and_bias(self):
        Neuron = nn_attr("Neuron")
        n = Neuron(2, nonlin=False)
        out = n(_values([3.0, -1.0]))
        out.backward()
        observed = (n.w[0].grad, n.w[1].grad, n.b.grad)
        assert observed == (3.0, -1.0, 1.0), (
            f"linear neuron output w0*3 + w1*(-1) + b, after out.backward(): expected (w0.grad, w1.grad, b.grad) = "
            f"(3.0, -1.0, 1.0), observed {observed}. The forward pass must use the very Values stored in .w and .b. "
            f""
        )


# ── Task 7: Layer and MLP (forward) ───────────────────────────────────────────


class TestLayerAndMLP:
    def test_layer_outputs_and_neurons(self):
        Layer, Neuron, Value = nn_attr("Layer"), nn_attr("Neuron"), value_cls()
        layer = Layer(2, 3)
        assert isinstance(getattr(layer, "neurons", None), list) and len(layer.neurons) == 3, (
            f"Layer(2, 3).neurons should be a list of 3 Neurons, observed {getattr(layer, 'neurons', None)!r}. "
            f""
        )
        assert all(isinstance(n, Neuron) for n in layer.neurons), f"every item of .neurons must be a Neuron."
        out3 = layer(_values([0.5, -0.5]))
        assert isinstance(out3, list) and len(out3) == 3, (
            f"Layer(2, 3)(x) should be a list of 3 Values, observed {out3!r}."
        )
        out1 = Layer(2, 1)(_values([0.5, -0.5]))
        assert isinstance(out1, Value), (
            f"Layer(2, 1)(x) should return the single Value itself, not a list; observed {type(out1).__name__}. "
            f""
        )

    def test_layer_passes_keywords(self):
        Layer = nn_attr("Layer")
        layer = Layer(1, 1, nonlin=False)
        layer.neurons[0].w[0].data, layer.neurons[0].b.data = 1.0, -1.0
        out = layer(_values([-2.0]))
        assert abs(out.data + 3.0) < 1e-12, (
            f"Layer(1, 1, nonlin=False) should pass nonlin=False to its neurons (linear output -3.0), observed {out.data}. "
            f""
        )

    def test_mlp_layers_shapes(self):
        MLP = nn_attr("MLP")
        m = MLP(2, [3, 4, 1])
        layers = getattr(m, "layers", None)
        assert isinstance(layers, list) and len(layers) == 3, (
            f"MLP(2, [3, 4, 1]).layers should be a list of 3 Layers, observed {layers!r}."
        )
        widths = [len(layer.neurons) for layer in layers]
        fan_in = [len(layer.neurons[0].w) for layer in layers]
        assert widths == [3, 4, 1] and fan_in == [2, 3, 4], (
            f"MLP(2, [3, 4, 1]): layer widths should be [3, 4, 1] and inputs per neuron [2, 3, 4], "
            f"observed widths {widths}, inputs {fan_in}."
        )

    def test_init_order(self):
        MLP = nn_attr("MLP")
        random.seed(7)
        m = MLP(2, [3, 1])
        random.seed(7)
        expected = []
        for nin, nout in [(2, 3), (3, 1)]:
            for _ in range(nout):
                expected += [random.uniform(-1, 1) for _ in range(nin)] + [0.0]
        observed = _datas(_attr_params(m))
        assert observed == expected, (
            f"MLP(2, [3, 1]) after random.seed(7): weights should be drawn layer by layer, neuron by neuron, "
            f"weights then bias (read here through .layers/.neurons/.w/.b).\n  expected {expected}\n  observed {observed}\n"
            f""
        )

    def test_returns_single_value_and_last_layer_is_linear(self):
        MLP, Value = nn_attr("MLP"), value_cls()
        random.seed(0)
        m = MLP(2, [16, 16, 1])
        out = m(_values([0.5, -1.0]))
        assert isinstance(out, Value), (
            f"MLP(2, [16, 16, 1])(x) should return one Value, observed {type(out).__name__}."
        )
        last = m.layers[-1].neurons[0]
        for w in last.w:
            w.data = 0.0
        last.b.data = -1.0
        out = m(_values([0.5, -1.0]))
        assert out.data == -1.0, (
            f"with the output neuron's weights 0 and bias -1, the output should be -1.0 (the last layer is linear), "
            f"observed {out.data}."
        )

    def test_hidden_layers_use_relu(self):
        MLP = nn_attr("MLP")
        m = MLP(1, [2, 1])
        for n in m.layers[0].neurons:
            n.w[0].data, n.b.data = 1.0, 0.0
        out_n = m.layers[1].neurons[0]
        out_n.w[0].data, out_n.w[1].data, out_n.b.data = 1.0, 1.0, 0.5
        out = m(_values([-2.0]))  # both hidden ReLUs see -2 -> 0, output 0 + 0 + 0.5
        assert abs(out.data - 0.5) < 1e-12, (
            f"MLP(1, [2, 1]) with all weights 1, hidden biases 0, output bias 0.5, input -2: the hidden ReLUs "
            f"give 0, so the output is 0.5; observed {out.data}. (-3.5 would mean the hidden layer is linear.) "
            f""
        )

    def test_forward_matches_matrix_formula(self):
        MLP = nn_attr("MLP")
        random.seed(3)
        m = MLP(2, [4, 3, 1])
        X = [[0.3, -1.2], [1.5, 0.4], [-0.7, 0.9], [0.1, 0.1]]
        h, _, _ = _torch_mlp(m, [2, 4, 3, 1], X)
        ours = [m(_values(x)).data for x in X]
        theirs = h[:, 0].tolist()
        assert all(abs(o - t) < 1e-9 for o, t in zip(ours, theirs)), (
            f"MLP(2, [4, 3, 1]) outputs on 4 points vs the matrix formula relu(x W1^T + b1) ... (torch):\n"
            f"  torch {theirs}\n  yours {ours}\n"
        )


# ── Task 8: Module, parameters(), zero_grad() ─────────────────────────────────


class TestParameters:
    def test_module_base_class(self):
        Module = nn_attr("Module")
        assert Module().parameters() == [], f"Module().parameters() should return an empty list."
        for name, make in [("Neuron", lambda: nn_attr("Neuron")(2)), ("Layer", lambda: nn_attr("Layer")(2, 2)),
                           ("MLP", lambda: nn_attr("MLP")(2, [2, 1]))]:
            assert isinstance(make(), Module), (
                f"{name} should be a subclass of Module (class {name}(Module): ...)."
            )

    def test_neuron_parameters_are_its_own_values(self):
        Neuron = nn_attr("Neuron")
        n = Neuron(3)
        params = n.parameters()
        assert len(params) == 4, (
            f"Neuron(3) should have 3 weights + 1 bias = 4 parameters, observed {len(params)}."
        )
        expected = list(n.w) + [n.b]
        assert all(p is q for p, q in zip(params, expected)), (
            f"Neuron.parameters() should return the very objects n.w[0], n.w[1], n.w[2], n.b in that order "
            f"(not copies, bias last)."
        )

    @pytest.mark.parametrize("nin, nouts, expected", [(2, [16, 16, 1], 337), (3, [4, 4, 1], 41), (1, [1], 2)])
    def test_parameter_counts(self, nin, nouts, expected):
        MLP = nn_attr("MLP")
        params = MLP(nin, nouts).parameters()
        assert len(params) == expected, (
            f"MLP({nin}, {nouts}) should have {expected} parameters, observed {len(params)}. "
            f"Each layer has (fan_in + 1) * fan_out."
        )
        assert len({id(p) for p in params}) == expected, (
            f"parameters() returned the same Value object more than once."
        )

    def test_layer_parameter_count(self):
        Layer = nn_attr("Layer")
        n = len(Layer(4, 3).parameters())
        assert n == 15, (
            f"Layer(4, 3) has 3 neurons x (4 weights + 1 bias) = 15 parameters, observed {n}."
        )

    def test_mlp_parameter_order_and_identity(self):
        MLP = nn_attr("MLP")
        random.seed(7)
        m = MLP(2, [3, 1])
        random.seed(7)
        expected = []
        for nin, nout in [(2, 3), (3, 1)]:
            for _ in range(nout):
                expected += [random.uniform(-1, 1) for _ in range(nin)] + [0.0]
        params = m.parameters()
        assert _datas(params) == expected, (
            f"MLP(2, [3, 1]) after random.seed(7): parameters() should list layer by layer, neuron by neuron, "
            f"weights then bias.\n  expected {expected}\n  observed {_datas(params)}\n"
        )
        assert all(p is q for p, q in zip(params, _attr_params(m))), (
            "MLP.parameters() should return the very Value objects stored in .layers[i].neurons[j].w / .b, not copies. "
            f""
        )

    def test_zero_grad(self):
        Neuron, MLP = nn_attr("Neuron"), nn_attr("MLP")
        n = Neuron(3, nonlin=False)
        n(_values([1.0, 2.0, 3.0])).backward()
        assert any(p.grad != 0 for p in n.parameters()), f"precondition: backward should have produced nonzero grads."
        n.zero_grad()
        assert all(p.grad == 0 for p in n.parameters()), (
            f"after zero_grad() every parameter's grad should be 0.0, observed {[p.grad for p in n.parameters()]}. "
            f""
        )
        random.seed(1)
        m = MLP(2, [3, 1])
        m(_values([1.0, -1.0])).backward()
        m.zero_grad()
        left = [p.grad for p in _attr_params(m) if p.grad != 0]
        assert not left, f"after MLP.zero_grad() some weights still have nonzero grads: {left}."

    def test_mlp_gradients_match_torch(self):
        MLP = nn_attr("MLP")
        random.seed(3)
        sizes = [2, 4, 3, 1]
        m = MLP(2, sizes[1:])
        X = [[0.3, -1.2], [1.5, 0.4], [-0.7, 0.9], [0.1, 0.1]]
        y = [1, -1, 1, -1]
        scores = [m(_values(x)) for x in X]
        Value = value_cls()
        terms = [(Value(1.0) + Value(-yi) * si).relu() for yi, si in zip(y, scores)]
        loss = sum(terms, Value(0.0)) * Value(1.0 / len(X))
        m.zero_grad()
        loss.backward()

        # torch replica with matrices: layer l has W (nout, nin) and b (nout,), built from
        # the flat parameter list (neuron by neuron: its nin weights, then its bias).
        flat = [p.data for p in m.parameters()]
        Ws, bs, i = [], [], 0
        for nin, nout in zip(sizes[:-1], sizes[1:]):
            rows, biases = [], []
            for _ in range(nout):
                rows.append(flat[i:i + nin]); biases.append(flat[i + nin]); i += nin + 1
            Ws.append(torch.tensor(rows, dtype=torch.float64, requires_grad=True))
            bs.append(torch.tensor(biases, dtype=torch.float64, requires_grad=True))
        h = torch.tensor(X, dtype=torch.float64)
        for l, (W, b) in enumerate(zip(Ws, bs)):
            h = h @ W.T + b
            if l < len(Ws) - 1:
                h = torch.relu(h)
        tloss = torch.relu(1 - torch.tensor(y, dtype=torch.float64) * h[:, 0]).mean()
        tloss.backward()
        tgrads = []
        for W, b in zip(Ws, bs):
            for r in range(W.shape[0]):
                tgrads += W.grad[r].tolist() + [b.grad[r].item()]

        assert abs(loss.data - tloss.item()) < 1e-9, (
            f"MLP loss: torch {tloss.item():.10f}, yours {loss.data:.10f}."
        )
        ours = [p.grad for p in m.parameters()]
        worst = max(range(len(ours)), key=lambda k: abs(ours[k] - tgrads[k]))
        assert abs(ours[worst] - tgrads[worst]) < 1e-9, (
            f"MLP(2, [4, 3, 1]) parameter gradients differ from torch.autograd; worst is parameter #{worst}: "
            f"torch {tgrads[worst]:.10f}, yours {ours[worst]:.10f}."
        )
