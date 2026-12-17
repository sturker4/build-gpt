"""Module 01 — a tiny neural-network library on top of your Value (YOURS to write).

Read ``modules/01_autograd_engine/01_autograd_engine.ipynb`` §9–§11 first. You write this file over
Tasks 6–8; the tag [Task n] says when each piece arrives. Names and signatures are FROZEN. Plain Python, ``random`` and your own ``Value`` only.

CONTRACT
========

[Task 6] class Neuron          (in Task 8 it becomes ``class Neuron(Module)``)
    ``Neuron(nin, nonlin=True)``
        nin:    number of inputs.
        nonlin: if True the output goes through ReLU; if False the neuron is linear.
    Arithmetic uses only the required Value operators (engine.py Task 5): no
    plain-number operands.
    Attributes, created in this order in ``__init__``:
        .w  a list of ``nin`` Values, w[i].data = random.uniform(-1, 1), drawn one after
            another for i = 0, 1, ..., nin-1 with Python's ``random`` module (the caller
            seeds it with ``random.seed(...)``; do not seed inside the class);
        .b  one Value with data 0.0 (no random draw).
    ``neuron(x)`` (``__call__``) where x is a list of ``nin`` Values:
        returns one Value, the neuron's output as defined in notebook §9: ReLU of the
        weighted sum of the inputs plus the bias if nonlin, else that sum without ReLU.
        It must use the very Values in .w and .b.

[Task 7] class Layer           (in Task 8: ``class Layer(Module)``)
    ``Layer(nin, nout, **kw)``: attribute ``.neurons``, a list of ``nout`` Neurons, each
        ``Neuron(nin, **kw)``, created in order (``Layer(2, 3, nonlin=False)`` makes three
        linear neurons).
    ``layer(x)``: list of the ``nout`` neuron outputs, in order; but if ``nout == 1``
        return that single Value itself (not a one-element list).

[Task 7] class MLP             (in Task 8: ``class MLP(Module)``)
    ``MLP(nin, nouts)`` with nouts a list of layer widths, e.g. ``MLP(2, [16, 16, 1])``:
        attribute ``.layers``: ``Layer(2, 16)``, ``Layer(16, 16)``, ``Layer(16, 1)``
        created in that order; every layer uses ReLU neurons EXCEPT the last, which is
        linear (``nonlin=False``).
    ``mlp(x)``: feed x through the layers in order; returns what the last layer returns
        (a single Value when the last width is 1). Hidden widths are >= 2 in this course
        (a hidden layer of width 1 would hand the next layer a single Value, not a list).

[Task 8] class Module          (the common parent of the three classes above)
    .parameters() -> list[Value]   returns ``[]`` here; subclasses override it.
    .zero_grad() -> None           sets ``.grad = 0.0`` on every Value in
                                   ``self.parameters()``.
    Overrides, all returning the very Value objects (never copies):
        Neuron.parameters() -> ``w + [b]`` (weights in order, then the bias);
        Layer.parameters()  -> the neurons' parameters concatenated, neuron 0 first;
        MLP.parameters()    -> the layers' parameters concatenated, first layer first.

Example (after Task 8):
    >>> import random; random.seed(0)
    >>> model = MLP(2, [16, 16, 1])
    >>> len(model.parameters())        # (2*16 + 16) + (16*16 + 16) + (16*1 + 1)
    337
    >>> out = model([Value(0.5), Value(-1.0)])       # one Value
    >>> model.layers[0].neurons[0].w[0] is model.parameters()[0]
    True
"""

import random

from mygpt.micrograd.engine import Value

# Write your code below this line.
random.seed(34)
class Module:
  def parameters(self):
    return []

  def zero_grad(self):
    for val in self.parameters():
      val.grad = 0

  
class Neuron(Module):

   def __init__(self, nin: int, nonlin=True):
     self.nin = nin
     self.nonlin = nonlin
     self.w = [Value(random.uniform(-1, 1)) for _ in range(nin)]
     self.b = Value(0)

   def __call__(self, x):
     out = self.b + sum((ws * xs for ws, xs in zip(self.w, x)), Value(0))
     if self.nonlin:
       out = out.relu()
     return out

   def parameters(self):
     return self.w + [self.b]

class Layer(Module):
   def __init__(self, nin, nout, nonlin=True):
      self.neurons = [Neuron(nin, nonlin) for _ in range(nout)]

   def __call__(self, x):
      out = [neuron(x) for neuron in self.neurons]

      return out if len(out) > 1 else out[0]

   def parameters(self):
     lst = []
     for nrn in self.neurons:
        lst.extend(nrn.parameters())
     return lst

class MLP(Module):      
   def __init__(self, nin, nouts):
     dims = [nin] + nouts
     self.layers = [Layer(dims[i], dims[i+1], (i < len(nouts) - 1)) for i in range(len(nouts))]

   def __call__(self, x):
     for layer in self.layers:
        x = layer(x)
     return x
   
   def parameters(self):
     lst = []
     for lyr in self.layers:
        lst.extend(lyr.parameters())
     return lst
