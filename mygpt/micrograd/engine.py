"""Module 01 — a scalar automatic-differentiation engine (YOURS to write).

Read ``modules/01_autograd_engine/01_autograd_engine.ipynb``; it introduces every piece right before
the task that needs it. You build ONE class, ``Value``, in this file over Tasks 1–5,
adding to the same class each time. The contract below is the finished class; the tag
[Task n] says when each piece arrives. Names and signatures are FROZEN.

Allowed tools: plain Python and the ``math`` module. No ``torch``, no ``numpy``, no
upstream ``micrograd`` (a test checks the import lines of this file).

CONTRACT
========

class Value
-----------
One scalar number in a computational graph, plus the gradient of a final output with
respect to it.

[Task 1] ``Value(data, _children=(), _op="")``
    data:      a Python ``int`` or ``float``; stored in ``.data``.
    _children: a tuple of the ``Value`` objects this one was computed from. Empty for a
               value you create yourself (an input or a parameter).
    _op:       a short string naming the operation that produced it: ``"+"`` for
               addition, ``"*"`` for multiplication, ``"tanh"`` for tanh, ``""`` for a
               value you create yourself (other operations: any label you like).

[Task 1] Attributes:
    .data   the number.
    .grad   a float, starts at ``0.0``. After ``root.backward()`` (Task 4) it holds
            d(root)/d(this value).
    ._prev  the children, as a ``set`` built from ``_children``. It must hold the very
            operand objects (not copies). The provided graph printer reads it.
    ._op    the label above.

[Task 1] ``repr(v)`` (``__repr__``) shows the number, e.g. ``Value(data=2.0)``.

[Task 1] ``a + b`` and ``a * b`` where BOTH are Values: a NEW Value with the sum or
    product of the two ``.data`` values, the two operands as its children, and op
    ``"+"`` or ``"*"``. The operands are never changed. (Plain-number operands are an optional extension.)

[Task 2] ``a.tanh()``: a new Value with data ``math.tanh(a.data)``, only child ``a``,
    op ``"tanh"``.

[Task 3] ``._backward``: an attribute holding a function of NO arguments.
    * Every new Value gets a default that does nothing (``lambda: None``); a value you
      create yourself keeps it.
    * Each operation (``+``, ``*``, ``tanh`` now, ``relu`` in Task 5) replaces it on the
      RESULT ``out`` with a function that passes ``out``'s gradient on to the children:
      if ``out.grad`` holds d(root)/d(out), running it ADDS to each child's ``.grad``
      the part of d(root)/d(child) that flows through ``out`` (notebook §5-§6 derive each
      operation's rule). Tests call it directly (``out.grad = 2.0; out._backward()``).
    * It changes only the children's ``.grad``; ``out.data`` and ``out.grad`` stay as
      they are.

[Task 4] ``a.backward() -> None``
    Computes d(a)/d(v) for every ``Value`` v that ``a`` was computed from and leaves it
    in ``v.grad``; ``a.grad`` itself ends up 1.0. Every node's ``_backward`` runs
    exactly once, and only after every node that uses it has passed its gradient on
    (notebook §7). A node used more than once must end up with the SUM of the contributions from all
    of its uses: after ``b = a + a; b.backward()``, ``a.grad == 2.0``.
    It does not reset any gradient first: gradients ACCUMULATE. Calling it on a second
    graph that shares leaves adds to those leaves' ``.grad``.

[Task 5] Required: a.relu()
    New Value: input data if positive, else 0.0; input is its child; op "relu".
    Its _backward follows the same rule as the other operations; at an input of
    exactly 0 the derivative counts as 0. It changes only the input's gradient.
    Arithmetic operands in the required path are always Values. Number wrapping,
    reflected operators, subtraction, division, powers, exp and log are OPTIONAL.
    Use a Value starting point for sum. Later model inputs are lists of Values.

[Optional extension, formerly the rest of Task 5]
Plain numbers and the remaining operators. The other operand may now be a
    ``Value`` or a plain ``int``/``float``; a plain number is wrapped in a new childless
    ``Value`` first. Every operator returns a NEW ``Value``.

    a + b,  b + a     (__add__, __radd__)        a * b,  b * a     (__mul__, __rmul__)
    a - b,  b - a     (__sub__, __rsub__)        a / b,  b / a     (__truediv__, __rtruediv__)
    -a                (__neg__)
    a ** k            (__pow__) where k is a plain int or float (NOT a Value), e.g. a ** 2,
                      a ** -1, a ** 0.5.
    a.exp()   e ** a.data                 (``math.exp``)
    a.log()   natural log of a.data       (``math.log``; only called with a.data > 0)
    a.relu()  a.data if a.data > 0 else 0.0.
              Its local derivative is 1.0 if the OUTPUT is > 0, else 0.0 (so 0.0 at 0).
    ``**``, ``exp``, ``log``, ``relu`` each get their own ``_backward``. ``-``, ``/`` and
    unary ``-`` may be built from ``+``, ``*`` and ``**``; then they need none.

Rules:
    * Do NOT define ``__eq__`` on ``Value`` (it would make Values unhashable, and they
      must go into sets). Two Values are "the same node" only if they are the same object.

Tiny example (works from Task 4 on):
    >>> a = Value(2.0); b = Value(-3.0)
    >>> c = a * b + a          # c.data == -4.0 ; a is used twice
    >>> c.backward()
    >>> a.grad, b.grad, c.grad # dc/da = b + 1 = -2.0 ; dc/db = a = 2.0 ; root grad 1.0
    (-2.0, 2.0, 1.0)
"""

import math

# Write your code below this line.

class Value:
    def __init__(self, data, _children=(), _op=""):
      self.data = data
      self.grad = 0
      self._prev = set(_children)
      self._op = _op
      self._backward = lambda: None

    def topord(self, order: list, visited: set):
      if not self._prev:
        order.append(self)
        visited.add(self)
        return 
      for child in self._prev:
        if child not in visited:
          child.topord(order, visited)

      visited.add(self)
      order.append(self)

    def __repr__(self):
      return f"Value({self.data})"

    def __add__(self, other):
      new = Value(self.data + other.data, (self, other), "+")

      def backward():
          other.grad += new.grad 
          self.grad += new.grad
      
      new._backward = backward

      return new

    def __mul__(self, other):
      new =  Value(self.data * other.data, (self, other), "*")

      def backward():

          other.grad += new.grad * self.data 
          self.grad += new.grad * other.data

      new._backward = backward
      return new 
    
    def tanh(self):
      new = Value(math.tanh(self.data), [self], "tanh")

      def backward():

          self.grad += new.grad * (1 - math.tanh(self.data) ** 2)

      new._backward = backward
      return new

    def relu(self):
      val = 0 if self.data < 0 else self.data
      new = Value(val, [self], "relu")

      def backward():
        if val == 0:
           self.grad += 0
        else:
           self.grad += new.grad * 1
      
      new._backward = backward  
      return new
    def backward(self):
      top_ord = []
      visited = set()
      self.topord(top_ord, visited)
      self.grad = 1
      for node in reversed(top_ord):
        node._backward()

   

