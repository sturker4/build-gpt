"""Module 04 warm-up rep (from memory): the tanh step of Module 03's backward pass.

Write this from memory, without opening your Module 03 file or notebook, and without
importing it (a test checks that this file never names the Module 03 module). If you are
stuck for more than ~15 minutes, look back, close it, and write it again.

-----------------------------------------------------------------------------------------
tanh_backward
    What it is for: the one line inside your Module 03 ``backward`` that carries the
    gradient back through the hidden layer's tanh, written as its own two-input function.
    (There was no separate function for it in Module 03; you are lifting that line out.)
    Input 1: the gradient of the loss with respect to the tanh OUTPUT. Input 2: that
    output itself, as the forward pass computed it (you are not given the tanh input).
    Returns: the gradient of the loss with respect to the tanh INPUT.
    Behaviour the tests check: works for any shape and for float32 and float64; the result
    has the shape and dtype of the inputs; it agrees with PyTorch's own derivative; it
    does not change the tensors it is given.
    Questions to answer before writing:
    - Which numbers from the forward pass does this step need? Does it need the input of
      tanh at all, if it already has the output?
    - Each entry of the input affects only one entry of the output. What does that say
      about how the incoming gradient and the local derivative combine?
    Example call (the tests fix this order: incoming gradient first, tanh output second):
        tanh_backward(torch.tensor([2.0, 2.0]), torch.tensor([0.0, 0.5]))  ->  tensor([2.0, 1.5])

Forbidden (a test scans this file, comments included): PyTorch's automatic
differentiation in any form.
-----------------------------------------------------------------------------------------
"""

import torch

# Write your code below this line.
def tanh_backward(dh, h):
  return dh * (1-h**2)
