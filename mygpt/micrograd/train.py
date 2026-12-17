"""Module 01 — train a tiny classifier with your own engine (YOURS to write).

Read ``modules/01_autograd_engine/01_autograd_engine.ipynb`` §12 (Task 9) first. Names and
signatures are FROZEN. Plain Python plus your ``Value`` and ``MLP``.


CONTRACT
========

train_classifier(model, X, y, steps, lr) -> list[float]
    model: an ``MLP`` whose last layer has width 1 (``model(x)`` returns one Value, the
           "score" s; a positive score means "class +1").
    X:     list of N inputs, each a list of floats (e.g. from ``make_moons``).
    y:     list of N labels, each the int -1 or +1.
    steps: number of gradient-descent steps (int >= 0).
    lr:    learning rate (float), CONSTANT for every step.

    Full-batch gradient descent. Rules the tests check (the first test compares your
    first five losses with upstream micrograd running the same recipe, notebook §13):
      - every step uses the WHOLE dataset; the model takes lists of Values;
      - the loss is the mean hinge loss  L = (1/N) * sum_i max(0, 1 - y_i * s_i),
        s_i = the model's score for X[i], built as a Value so that its gradient
        reaches the parameters (only the required engine operators exist);
      - each step's gradients come from that step's loss alone;
      - each step moves every parameter by one plain gradient-descent step of size lr;
      - the number recorded for a step is L as a float, BEFORE that step's update.
    Returns the list of recorded losses, length ``steps``.

accuracy(model, X, y) -> float
    The model takes lists of Values (X holds plain floats).
    Predicted label for input x: +1 if model(x).data > 0, otherwise -1 (a score of
    exactly 0 predicts -1). Returns the fraction of the N inputs whose predicted label
    equals y_i, a float in [0, 1].

Example:
    >>> import random
    >>> from mygpt.micrograd.data import make_moons
    >>> X, y = make_moons(100, noise=0.1, seed=0)
    >>> random.seed(0); model = MLP(2, [16, 16, 1])
    >>> losses = train_classifier(model, X, y, steps=25, lr=0.3)
    >>> len(losses), round(losses[0], 4)
    (25, 0.927)
    >>> accuracy(model, X, y) >= 0.9
    True
"""

from mygpt.micrograd.engine import Value
from mygpt.micrograd.nn import MLP

# Write your code below this line.


def train_classifier(model, X, y, steps, lr):
    losses = []
    data = [[Value(val) for val in feature] for feature in X]
    labels = [Value(-val) for val in y]
    for _ in range(steps):
      s = [model(datap) for datap in data]
      errors =[Value(1) + si*yi for si, yi in zip(s, labels)]
      loss = sum([error.relu() for error in errors], Value(0)) * Value(1/len(y))
      model.zero_grad()
      loss.backward()
      for p in model.parameters():
        p.data -= lr * p.grad

      losses.append(loss.data)
    return losses

def accuracy(model, X, y):
    data = [[Value(val) for val in feature] for feature in X]
    s = [model(datap) for datap in data]
    print(s)
    loss = [1 if ((pred.data*label > 0) or (pred.data == 0 and label <= 0)) else -1 for pred, label in zip(s, y) ]
    print(loss)
    percent = (sum(loss) + len(loss)) / (2*len(loss))
    return percent
