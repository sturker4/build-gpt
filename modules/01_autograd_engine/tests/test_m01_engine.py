"""Module 01, Tasks 1–5 — your scalar autograd engine (mygpt/micrograd/engine.py).

You build ``Value`` in five steps, and each test class needs only the code of its own
task and the tasks before it:

  Task 1 TestValueAddMul      construction, __repr__, + and * between Values, _prev, _op
  Task 2 TestTanhForward      tanh (forward only)
  Task 3 TestLocalDerivatives each operation's _backward, called directly (+, *, tanh)
  Task 4 TestBackward         backward() over a whole graph (Values only, + * tanh)
  Task 5 TestMoreOps          plain-number operands and every remaining operator

Where the expected numbers come from:
  * forward values: hand arithmetic / Python's ``math`` module, written in comments;
  * local derivatives: hand calculus, numeric values in comments;
  * full gradients: the hand tables of notebook §5 (written in comments), plus
    ``torch.autograd`` on the SAME expression evaluated on your ``Value`` and on float64
    torch tensors (torch is the oracle; version in tests/fixtures/PROVENANCE.md), plus
    central finite differences, which need nothing but your forward pass.

Failure messages say what was compared and what was observed, never how to fix it.
"""

import importlib
import math
import re
from pathlib import Path

import pytest
import torch

from mygpt_support.testing import learner_attr

ENGINE = "mygpt.micrograd.engine"

# The neuron of notebook §5 (Karpathy's lecture): o = tanh(x1*w1 + x2*w2 + b)
X1, X2, W1, W2, B = 2.0, 0.0, -3.0, 1.0, 6.8813735870195432


def V():
    """Fetch the learner's Value class (NotImplementedError if not written yet)."""
    return learner_attr(ENGINE, "Value", "M01")


def close(x, y, tol=1e-6):
    return abs(x - y) <= tol * max(1.0, abs(y))


def child_ids(node):
    prev = getattr(node, "_prev", None)
    assert prev is not None, (
        f"this Value has no `_prev` attribute; __init__ should store the children it receives "
        f"(as a set)."
    )
    return {id(p) for p in prev}, list(prev)


def build_L(Value):
    """L = (a*b + c) * f at a=2, b=-3, c=10, f=-2, with every node named."""
    a, b, c, f = Value(2.0), Value(-3.0), Value(10.0), Value(-2.0)
    e = a * b
    d = e + c
    L = d * f
    return dict(a=a, b=b, c=c, f=f, e=e, d=d, L=L)


# By hand (notebook §5):  L = d*f = 4 * -2 = -8
#   dL/dd = f = -2 ; dL/df = d = 4 ; '+' passes -2 to c and e ; dL/da = -2 * b = 6 ; dL/db = -2 * a = -4
L_GRADS = dict(L=1.0, f=4.0, d=-2.0, c=-2.0, e=-2.0, a=6.0, b=-4.0)


def build_neuron(Value):
    x1, x2, w1, w2, b = Value(X1), Value(X2), Value(W1), Value(W2), Value(B)
    x1w1 = x1 * w1
    x2w2 = x2 * w2
    x1w1x2w2 = x1w1 + x2w2
    n = x1w1x2w2 + b
    o = n.tanh()
    return dict(x1=x1, x2=x2, w1=w1, w2=w2, b=b, x1w1=x1w1, x2w2=x2w2, x1w1x2w2=x1w1x2w2, n=n, o=o)


# By hand (notebook §5): n = -6 + 0 + 6.88137 = 0.88137, o = tanh(n) = 0.70711 = 1/sqrt(2)
#   do/dn = 1 - o**2 = 0.5 ; '+' passes 0.5 to b, x1w1x2w2, x1w1, x2w2
#   x1.grad = w1 * 0.5 = -1.5 ; w1.grad = x1 * 0.5 = 1.0 ; x2.grad = w2 * 0.5 = 0.5 ; w2.grad = x2 * 0.5 = 0.0
NEURON_GRADS = dict(o=1.0, n=0.5, b=0.5, x1w1x2w2=0.5, x1w1=0.5, x2w2=0.5, x1=-1.5, w1=1.0, x2=0.5, w2=0.0)


def compare_grads(nodes, expected, what, task, tol=1e-9):
    observed = {k: nodes[k].grad for k in expected}
    bad = [k for k in expected if abs(observed[k] - expected[k]) > tol]
    assert not bad, (
        f"{what}: gradients differ at {bad}.\n  expected {expected}\n  observed {observed}\n"
        f""
    )


# ── Rule: plain Python + math only ────────────────────────────────────────────


def test_engine_uses_plain_python_only():
    V()  # fails with "not written yet" until Value exists
    path = Path(importlib.import_module(ENGINE).__file__)
    src = path.read_text(encoding="utf-8")
    bad = re.findall(r"^\s*(?:from|import)\s+(torch|numpy|micrograd|sklearn|jax|scipy)\b", src, flags=re.M)
    assert not bad, (
        f"mygpt/micrograd/engine.py imports {sorted(set(bad))}. In Module 01 the engine is plain "
        "Python plus `math`; torch appears only in the tests, as the oracle."
    )


# ── Task 1: Value with + and * (Value operands only) ─────────────────────────


class TestValueAddMul:
    def test_construct_data_and_grad(self):
        Value = V()
        a = Value(2.0)
        assert a.data == 2.0, f"Value(2.0).data should be 2.0, observed {a.data!r}."
        assert a.grad == 0, f"a new Value's .grad should start at 0.0, observed {a.grad!r}."
        ids, _ = child_ids(a)
        assert len(ids) == 0, (
            f"a Value you create yourself has no children: expected empty _prev, observed {a._prev!r}. "
            f""
        )

    def test_children_and_op_arguments_are_stored(self):
        Value = V()
        a = Value(2.0)
        c = Value(5.0, (a,), "test")
        assert c.data == 5.0, f"Value(5.0, (a,), 'test').data should be 5.0, observed {c.data!r}."
        ids, _ = child_ids(c)
        assert isinstance(c._prev, set), (
            f"Value(5.0, (a,), 'test')._prev should be a set built from the children tuple, observed a "
            f"{type(c._prev).__name__}: {c._prev!r}. The contract asks for a set because a set holds each node once "
            f"and finds members by object identity (two different Values with equal data stay distinct), which is "
            f"how backward() and the graph printer treat nodes."
        )
        assert ids == {id(a)}, (
            f"Value(5.0, (a,), 'test')._prev should contain exactly a, observed {c._prev!r}."
        )
        assert c._op == "test", (
            f"Value(5.0, (a,), 'test')._op should be 'test', observed {getattr(c, '_op', None)!r}."
        )
        assert Value(1.0)._op == "", (
            f"a leaf's _op should default to '' (empty string), observed {Value(1.0)._op!r}."
        )

    def test_repr_shows_the_data(self):
        Value = V()
        r = repr(Value(2.5))
        assert "2.5" in r and not r.startswith("<"), (
            f"repr(Value(2.5)) should show the number, e.g. 'Value(data=2.5)'; observed {r!r}. "
            f"Python's default '<... object at 0x...>' means __repr__ is missing."
        )

    def test_add(self):
        Value = V()
        a, b = Value(2.0), Value(-3.0)
        out = a + b
        assert isinstance(out, Value), f"a + b should return a new Value, observed {type(out).__name__}."
        assert out.data == -1.0, f"Value(2.0) + Value(-3.0): expected data -1.0, observed {out.data}."
        assert out is not a and out is not b, f"a + b must return a NEW Value, not one of its operands."

    def test_mul(self):
        Value = V()
        a, b = Value(2.0), Value(-3.0)
        out = a * b
        assert isinstance(out, Value), f"a * b should return a new Value, observed {type(out).__name__}."
        assert out.data == -6.0, f"Value(2.0) * Value(-3.0): expected data -6.0, observed {out.data}."

    def test_prev_holds_the_operands_themselves(self):
        Value = V()
        a, b = Value(2.0), Value(-3.0)
        for name, out in [("a + b", a + b), ("a * b", a * b)]:
            ids, items = child_ids(out)
            assert ids == {id(a), id(b)}, (
                f"`{name}`: _prev should hold the two operand objects a and b themselves (same objects, "
                f"not copies), observed {items!r}."
            )

    def test_op_labels(self):
        Value = V()
        a, b = Value(2.0), Value(-3.0)
        assert (a + b)._op == "+", f"(a + b)._op should be '+', observed {(a + b)._op!r}."
        assert (a * b)._op == "*", f"(a * b)._op should be '*', observed {(a * b)._op!r}."

    def test_chained_expression_and_operands_unchanged(self):
        Value = V()
        a, b, c = Value(2.0), Value(-3.0), Value(10.0)
        e = a * b
        d = e + c  # 2 * -3 + 10 = 4
        assert d.data == 4.0, f"Value(2.0) * Value(-3.0) + Value(10.0): expected 4.0, observed {d.data}."
        ids, items = child_ids(d)
        assert ids == {id(e), id(c)}, (
            f"d = e + c: d._prev should hold the node e and c, observed {items!r}."
        )
        assert (a.data, b.data, c.data) == (2.0, -3.0, 10.0), (
            f"operators must not change their operands' .data."
        )
        assert (a.grad, b.grad, c.grad) == (0, 0, 0), f"operators must not change their operands' .grad."


# ── Task 2: tanh (forward only) ──────────────────────────────────────────────


class TestTanhForward:
    @pytest.mark.parametrize("x, expected", [(0.5, 0.462117), (-2.0, -0.964028), (0.0, 0.0), (20.0, 1.0)])
    def test_values(self, x, expected):
        Value = V()
        out = Value(x).tanh()
        assert isinstance(out, Value), (
            f"Value({x}).tanh() should return a new Value, observed {type(out).__name__}."
        )
        assert abs(out.data - expected) < 1e-6, (
            f"Value({x}).tanh(): expected {expected}, observed {out.data}."
        )

    def test_structure(self):
        Value = V()
        a = Value(0.5)
        out = a.tanh()
        ids, items = child_ids(out)
        assert ids == {id(a)}, (
            f"a.tanh()._prev should hold exactly a (the same object), observed {items!r}."
        )
        assert out._op == "tanh", f"a.tanh()._op should be 'tanh', observed {out._op!r}."
        assert a.data == 0.5 and a.grad == 0, f"tanh must not change its operand."

    def test_neuron_forward(self):
        Value = V()
        nodes = build_neuron(Value)
        # n = 2*-3 + 0*1 + 6.8813735870195432 = 0.8813735870195432 ; tanh(n) = 1/sqrt(2)
        assert abs(nodes["n"].data - 0.8813735870195432) < 1e-12, (
            f"neuron n: expected 0.881374, observed {nodes['n'].data}."
        )
        assert abs(nodes["o"].data - 1 / math.sqrt(2)) < 1e-9, (
            f"neuron o = tanh(x1*w1 + x2*w2 + b): expected 0.7071068, observed {nodes['o'].data}."
        )


# ── Task 3: local derivatives (each op's _backward, called directly) ──────────


def _local(out, upstream=2.0):
    """Set out.grad as if it came from above, then run only this node's _backward."""
    out.grad = upstream
    out._backward()


class TestLocalDerivatives:
    def test_leaf_backward_does_nothing(self):
        Value = V()
        a = Value(1.0)
        assert callable(getattr(a, "_backward", None)), (
            f"every Value needs a `_backward` attribute holding a zero-argument function "
            f"(for a leaf: one that does nothing)."
        )
        a._backward()
        assert a.grad == 0, f"a leaf's _backward must not change any grad; observed a.grad={a.grad}."

    def test_add(self):
        Value = V()
        a, b = Value(2.0), Value(-3.0)
        _local(a + b)  # upstream grad 2.0
        assert (a.grad, b.grad) == (2.0, 2.0), (
            f"after c = a + b, c.grad = 2.0, c._backward(): expected a.grad = b.grad = 2.0, "
            f"observed ({a.grad}, {b.grad}). (0.0, 0.0) means c._backward did nothing."
        )

    def test_mul(self):
        Value = V()
        a, b = Value(2.0), Value(-3.0)
        _local(a * b)
        assert (a.grad, b.grad) == (-6.0, 4.0), (
            f"after c = a * b (a=2, b=-3), c.grad = 2.0, c._backward(): expected a.grad = -6.0, b.grad = 4.0, "
            f"observed ({a.grad}, {b.grad})."
        )

    def test_tanh(self):
        Value = V()
        a = Value(0.5)
        _local(a.tanh())  # (1 - tanh(0.5)**2) * 2 = 0.786448 * 2 = 1.572895
        assert abs(a.grad - 1.572895) < 1e-6, (
            f"c = a.tanh() at a=0.5, c.grad = 2.0: expected a.grad = 1.572895, observed {a.grad}."
        )

    def test_backward_does_not_touch_its_own_node(self):
        Value = V()
        a, b = Value(2.0), Value(-3.0)
        c = a * b
        _local(c)
        assert c.grad == 2.0 and c.data == -6.0, (
            f"c._backward() should change only the children's grads; observed c.data={c.data}, c.grad={c.grad}. "
            f""
        )

    def test_manual_sweep_on_L(self):
        Value = V()
        nodes = build_L(Value)
        nodes["L"].grad = 1.0
        for k in ("L", "d", "e"):  # each node after every node that uses it
            nodes[k]._backward()
        compare_grads(nodes, L_GRADS, "L = (a*b + c) * f, calling L._backward(), d._backward(), e._backward() by hand", 3)

    def test_manual_sweep_on_neuron(self):
        Value = V()
        nodes = build_neuron(Value)
        nodes["o"].grad = 1.0
        for k in ("o", "n", "x1w1x2w2", "x1w1", "x2w2"):
            nodes[k]._backward()
        compare_grads(nodes, NEURON_GRADS, "neuron o = tanh(x1*w1 + x2*w2 + b), _backward called by hand", 3)


# ── Task 4: backward() over the whole graph (Value operands, + * tanh) ────────


def _both(expr, *xs):
    """Evaluate expr on Values and on float64 torch leaves; backprop both."""
    Value = V()
    vs = [Value(x) for x in xs]
    out = expr(*vs)
    out.backward()
    ts = [torch.tensor(x, dtype=torch.float64, requires_grad=True) for x in xs]
    tout = expr(*ts)
    tout.backward()
    return out, vs, tout, ts


def _check(name, expr, *xs, tol=1e-6, task=4):
    out, vs, tout, ts = _both(expr, *xs)
    assert close(out.data, tout.item(), tol), (
        f"[{name}] forward: torch {tout.item():.10f}, yours {out.data:.10f}."
    )
    for i, (v, t) in enumerate(zip(vs, ts)):
        assert close(v.grad, t.grad.item(), tol), (
            f"[{name}] gradient of input #{i} (value {xs[i]}): torch.autograd {t.grad.item():.10f}, yours {v.grad:.10f}. "
            f""
        )


USED_TWICE = (
    "A node used twice gets a gradient contribution from BOTH uses, and the two must ADD "
    "(multivariable chain rule). If a _backward writes `child.grad = ...`, the second use overwrites "
    "the first. See notebook §7 'The bug you may have just hit'."
)


class TestBackward:
    def test_root_grad_is_one(self):
        Value = V()
        a, b, c = Value(2.0), Value(-3.0), Value(10.0)
        L = a * b + c
        L.backward()
        assert L.grad == 1.0, f"after L.backward(), L.grad should be 1.0 (dL/dL), observed {L.grad}."
        lone = Value(3.0)
        lone.backward()
        assert lone.grad == 1.0, (
            f"backward() on a lone leaf should set its grad to 1.0, observed {lone.grad}."
        )

    def test_L_matches_hand_table(self):
        Value = V()
        nodes = build_L(Value)
        nodes["L"].backward()
        compare_grads(nodes, L_GRADS, "L = (a*b + c) * f after L.backward()", 4)

    def test_neuron_matches_hand_numbers(self):
        Value = V()
        nodes = build_neuron(Value)
        nodes["o"].backward()
        compare_grads(nodes, NEURON_GRADS, "neuron o = tanh(x1*w1 + x2*w2 + b) after o.backward()", 4)

    def test_a_plus_a(self):
        Value = V()
        a = Value(3.0)
        b = a + a  # db/da = 2
        b.backward()
        assert a.grad == 2.0, (
            f"b = a + a, b.backward(): expected a.grad = 2.0, observed {a.grad}. " + USED_TWICE
        )

    def test_a_times_a_plus_a(self):
        Value = V()
        a = Value(1.5)
        c = a * a + a  # dc/da = 2a + 1 = 4.0
        c.backward()
        assert close(a.grad, 4.0), (
            f"c = a*a + a at a=1.5, c.backward(): expected a.grad = 2a + 1 = 4.0, observed {a.grad}. "
            + USED_TWICE
        )

    def test_calling_backward_closure_twice_adds_twice(self):
        Value = V()
        a, b = Value(2.0), Value(-3.0)
        c = a * b
        c.grad = 1.0
        c._backward()
        c._backward()
        assert a.grad == -6.0, (
            f"calling c._backward() twice (c = a*b, c.grad = 1) should ADD twice: expected a.grad = -6.0, "
            f"observed {a.grad}. " + USED_TWICE
        )

    def test_docstring_example(self):
        Value = V()
        a, b = Value(2.0), Value(-3.0)
        c = a * b + a
        c.backward()
        assert (a.grad, b.grad, c.grad) == (-2.0, 2.0, 1.0), (
            f"c = a*b + a at a=2, b=-3: expected (a.grad, b.grad, c.grad) = (-2.0, 2.0, 1.0), "
            f"observed ({a.grad}, {b.grad}, {c.grad}). " + USED_TWICE
        )

    def test_value_used_twice_vs_torch(self):
        _check("a*a + a", lambda a: a * a + a, 1.5)
        _check("a + a + a*b*a", lambda a, b: a + a + a * b * a, 0.7, -1.2)

    def test_diamond_graph(self):
        # The shared node is an INNER node b (not a leaf), so if b appeared twice in the
        # topological list its _backward would run twice and push too much into a.
        # By hand at a = 1.5:  b = 2a = 3;  d = (b+1)(b+3) = 4 * 6 = 24
        #   dd/db = (b+3) + (b+1) = 6 + 4 = 10;  db/da = 2;  dd/da = 10 * 2 = 20
        def expr(a, two, one, three):
            b = a * two
            return (b + one) * (b + three)

        Value = V()
        a = Value(1.5)
        d = expr(a, Value(2.0), Value(1.0), Value(3.0))
        d.backward()
        ta = torch.tensor(1.5, dtype=torch.float64, requires_grad=True)
        expr(ta, *[torch.tensor(v, dtype=torch.float64) for v in (2.0, 1.0, 3.0)]).backward()
        assert close(ta.grad.item(), 20.0), f"oracle check failed: torch gives {ta.grad.item()}"  # hand value agrees with torch
        assert close(d.data, 24.0), f"diamond forward: expected d = 24.0, observed {d.data}."
        assert close(a.grad, 20.0), (
            f"diamond b = a*2, d = (b+1) * (b+3) at a=1.5: expected a.grad = 20.0 (torch.autograd: {ta.grad.item()}), "
            f"observed {a.grad}. Two paths lead from b to d: b.grad must collect BOTH contributions (+=), and "
            f"b's _backward must run exactly once, after both have arrived."
        )

    def test_unequal_path_lengths_need_topological_order(self):
        # y feeds w both directly and through z, and x is used at the start and the end.
        # A node's _backward may only run after ALL of the nodes that use it have run.
        def expr(x, three):
            y = x * x
            z = y.tanh()
            w = y * three + z
            return w * x

        _check("unequal paths", expr, 0.5, 3.0)
        _check("unequal paths", expr, -1.1, 3.0)

    def test_grads_accumulate_across_graphs(self):
        Value = V()
        a = Value(2.0)
        (a * Value(3.0)).backward()
        (a * Value(5.0)).backward()
        assert a.grad == 8.0, (
            f"two separate graphs (a*3 then a*5), backward on each, no reset in between: expected a.grad = 3 + 5 = 8.0, "
            f"observed {a.grad}. backward() must not zero gradients, and _backward must add."
        )

    def test_deep_chain(self):
        Value = V()
        x, half = Value(1.0), Value(0.5)
        s = x
        for _ in range(300):
            s = s + x * half
        s.backward()  # s = x + 300 * 0.5 x  ->  ds/dx = 151 ; ds/dhalf = 300 x = 300
        assert close(x.grad, 151.0), (
            f"chain of 300 additions s = s + x*half: expected x.grad = 151.0, observed {x.grad}. x is used 301 times, "
            f"so its 301 contributions must all add up."
        )
        assert close(half.grad, 300.0), (
            f"chain of 300 additions s = s + x*half: expected half.grad = 300.0, observed {half.grad}. "
            f""
        )


# ── Task 5: plain numbers and the remaining operators ────────────────────────


@pytest.mark.optional_engine
class TestMoreOps:
    def test_plain_numbers_and_reversed_add_mul(self):
        Value = V()
        a = Value(2.0)
        cases = {
            "a + 5": (lambda: a + 5, 7.0),
            "5 + a": (lambda: 5 + a, 7.0),
            "a * 4": (lambda: a * 4, 8.0),
            "4 * a": (lambda: 4 * a, 8.0),
            "a + 0.5": (lambda: a + 0.5, 2.5),
        }
        for name, (fn, expected) in cases.items():
            out = fn()
            assert isinstance(out, Value), (
                f"`{name}` should return a Value, observed {type(out).__name__}. "
                f"A plain-number operand needs wrapping; reversed forms need __radd__/__rmul__."
            )
            assert close(out.data, expected), f"`{name}` with a=2: expected {expected}, observed {out.data}."
        assert a.data == 2.0, f"operators must not change their operands' .data."

    def test_sum_of_values(self):
        Value = V()
        vals = [Value(1.0), Value(2.0), Value(-0.5)]
        out = sum(vals)  # Python's sum starts at 0: 0 + v0 + v1 + v2
        assert isinstance(out, Value) and close(out.data, 2.5), (
            f"sum([Value(1.0), Value(2.0), Value(-0.5)]) should be a Value with data 2.5, observed {out!r}. "
            f"sum() starts from the int 0."
        )

    def test_neg_sub_div_and_reversed(self):
        Value = V()
        a, b = Value(2.0), Value(-3.0)
        cases = {
            "-a": (lambda: -a, -2.0),
            "a - b": (lambda: a - b, 5.0),
            "a - 1": (lambda: a - 1, 1.0),
            "10 - a": (lambda: 10 - a, 8.0),
            "a / b": (lambda: a / b, -2.0 / 3.0),
            "a / 4": (lambda: a / 4, 0.5),
            "3 / a": (lambda: 3 / a, 1.5),
        }
        for name, (fn, expected) in cases.items():
            out = fn()
            assert isinstance(out, Value), f"`{name}` should return a Value, observed {type(out).__name__}."
            assert close(out.data, expected), f"`{name}` with a=2, b=-3: expected {expected:.6f}, observed {out.data}."

    def test_pow_with_int_and_float_exponents(self):
        Value = V()
        a = Value(2.0)
        cases = {"a ** 3": (lambda: a ** 3, 8.0), "a ** -1": (lambda: a ** -1, 0.5),
                 "a ** 0.5": (lambda: a ** 0.5, math.sqrt(2.0)), "Value(4.0) ** 1.5": (lambda: Value(4.0) ** 1.5, 8.0)}
        for name, (fn, expected) in cases.items():
            out = fn()
            assert isinstance(out, Value), f"`{name}` should return a Value."
            assert close(out.data, expected), f"`{name}`: expected {expected:.6f}, observed {out.data}."

    def test_exp_log(self):
        Value = V()
        cases = {
            "Value(1.0).exp()": (lambda: Value(1.0).exp(), 2.718282),
            "Value(0.0).exp()": (lambda: Value(0.0).exp(), 1.0),
            "Value(1.0).log()": (lambda: Value(1.0).log(), 0.0),
            "Value(10.0).log()": (lambda: Value(10.0).log(), 2.302585),
        }
        for name, (fn, expected) in cases.items():
            out = fn()
            assert isinstance(out, Value), f"`{name}` should return a Value."
            assert abs(out.data - expected) < 1e-6, f"`{name}`: expected {expected}, observed {out.data}."


    def test_chained_expression(self):
        Value = V()
        a, b = Value(2.0), Value(-3.0)
        # (a*b + 10).tanh() * 2 - a/4  =  tanh(4)*2 - 0.5  =  0.999329*2 - 0.5  =  1.498659
        out = (a * b + 10).tanh() * 2 - a / 4
        assert close(out.data, 2 * math.tanh(4.0) - 0.5), (
            f"(a*b + 10).tanh() * 2 - a/4 at a=2, b=-3: expected 1.498659, observed {out.data}."
        )

    def test_local_mul_by_plain_number_either_side(self):
        Value = V()
        a = Value(2.0)
        _local(a * 4.0, upstream=1.0)
        assert a.grad == 4.0, (
            f"c = a * 4.0, c._backward() with c.grad=1: expected a.grad 4.0, observed {a.grad}."
        )
        a2 = Value(2.0)
        _local(4.0 * a2, upstream=1.0)
        assert a2.grad == 4.0, (
            f"c = 4.0 * a, c._backward() with c.grad=1: expected a.grad 4.0, observed {a2.grad}."
        )

    @pytest.mark.parametrize("k, expected", [(3, 24.0), (-1, -0.5), (0.5, 0.707107)])
    def test_local_pow(self, k, expected):
        # a = 2, upstream 2.0:  k=3 -> 2*3*2**2 = 24.0 ;  k=-1 -> 2*(-1)*2**-2 = -0.5 ;  k=0.5 -> 2*0.5*2**-0.5 = 0.707107
        Value = V()
        a = Value(2.0)
        _local(a ** k)
        assert abs(a.grad - expected) < 1e-6, (
            f"c = a ** {k} at a=2, c.grad = 2.0, c._backward(): expected a.grad = {expected}, observed {a.grad}. "
            f""
        )

    def test_local_exp(self):
        Value = V()
        a = Value(0.5)
        _local(a.exp())  # exp(0.5) * 2 = 1.648721 * 2 = 3.297443
        assert abs(a.grad - 3.297443) < 1e-6, (
            f"c = a.exp() at a=0.5, c.grad = 2.0: expected a.grad = 3.297443, observed {a.grad}."
        )

    def test_local_log(self):
        Value = V()
        a = Value(4.0)
        _local(a.log())  # (1/4) * 2 = 0.5
        assert abs(a.grad - 0.5) < 1e-9, f"c = a.log() at a=4, c.grad = 2.0: expected a.grad = 0.5, observed {a.grad}."

    def test_log_input_also_used_elsewhere(self):
        # c = a * log(a): the leaf a reaches c twice, directly through '*' and through log.
        # The '*' node uses the log node, so it always runs its _backward first; log's runs second.
        # By hand at a = 4:  dc/da = log(a) + a * (1/a) = log(4) + 1 = 1.386294 + 1 = 2.386294
        Value = V()
        a = Value(4.0)
        c = a * a.log()
        c.backward()
        ta = torch.tensor(4.0, dtype=torch.float64, requires_grad=True)
        (ta * ta.log()).backward()
        assert close(ta.grad.item(), math.log(4.0) + 1), f"oracle check failed: torch gives {ta.grad.item()}"
        assert close(a.grad, math.log(4.0) + 1), (
            f"c = a * a.log() at a=4, c.backward(): expected a.grad = log(4) + 1 = 2.386294 (torch.autograd: "
            f"{ta.grad.item():.6f}), observed {a.grad}. a receives gradient twice: 1.386294 from the '*' node and "
            f"(1/4) * 4 = 1.0 through log, and the two must ADD. Observing 1.0 means log's _backward replaced what "
            f"was already in a.grad."
        )


    def test_karpathy_sanity_expression_vs_torch(self):
        # From karpathy/micrograd test/test_engine.py::test_sanity_check
        def expr(x):
            z = 2 * x + 2 + x
            q = z.relu() + z * x
            h = (z * z).relu()
            return h + q + q * x

        _check("micrograd sanity", expr, -4.0, task=5)

    def test_karpathy_more_ops_vs_torch(self):
        # From karpathy/micrograd test/test_engine.py::test_more_ops (in-place += written out)
        def expr(a, b):
            c = a + b
            d = a * b + b ** 3
            c = c + c + 1
            c = c + (1 + c + (-a))
            d = d + (d * 2 + (b + a).relu())
            d = d + (3 * d + (b - a).relu())
            e = c - d
            f = e ** 2
            g = f / 2.0
            g = g + 10.0 / f
            return g

        _check("micrograd more_ops", expr, -4.0, 2.0, task=5)

    def test_exp_log_tanh_pow_div_vs_torch(self):
        def expr(a, b, c):
            return ((a * b).tanh() + (c.exp() / (a ** 2 + 1)).log() - b / c
                    + (2 - a).relu() * a ** 1.5 + 3 / (c - b))

        _check("transcendental mix", expr, 0.7, -1.3, 2.1, task=5)

    def test_central_finite_differences(self):
        Value = V()

        def f(a, b, c):
            return ((a * b).tanh() + (c.exp() / (a ** 2 + 1)).log() - b / c + 3 / (c - b)) * a

        xs = [0.7, -1.3, 2.1]
        vs = [Value(x) for x in xs]
        f(*vs).backward()
        h = 1e-6
        for i in range(3):
            plus = list(xs); plus[i] += h
            minus = list(xs); minus[i] -= h
            fd = (f(*[Value(x) for x in plus]).data - f(*[Value(x) for x in minus]).data) / (2 * h)
            assert abs(vs[i].grad - fd) < 1e-5 * max(1.0, abs(fd)), (
                f"input #{i}: backward gives {vs[i].grad:.8f}, central finite difference (f(x+h)-f(x-h))/2h with "
                f"h=1e-6 gives {fd:.8f}."
            )

    def test_deep_chain_with_plain_numbers(self):
        Value = V()
        x = Value(1.0)
        s = x
        for _ in range(300):
            s = s + x * 0.5
        s.backward()  # s = x + 300 * 0.5 x  ->  ds/dx = 151
        assert close(x.grad, 151.0), (
            f"chain of 300 additions s = s + x*0.5: expected x.grad = 151.0, observed {x.grad}."
        )


class TestReLU:
    def test_relu(self):
        Value = V()
        for x, expected in [(3.0, 3.0), (-2.0, 0.0), (0.0, 0.0)]:
            out = Value(x).relu()
            assert isinstance(out, Value), f"relu() should return a Value."
            assert out.data == expected, f"Value({x}).relu(): expected {expected}, observed {out.data}."


    def test_local_relu(self):
        Value = V()
        a, b, z = Value(3.0), Value(-2.0), Value(0.0)
        _local(a.relu())
        _local(b.relu())
        _local(z.relu())
        assert (a.grad, b.grad, z.grad) == (2.0, 0.0, 0.0), (
            f"relu with upstream 2.0: expected grad 2.0 at a=3, 0.0 at b=-2 and 0.0 at exactly 0, "
            f"observed ({a.grad}, {b.grad}, {z.grad})."
        )

