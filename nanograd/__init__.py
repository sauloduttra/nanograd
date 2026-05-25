"""nanograd - reverse-mode automatic differentiation in pure NumPy.

A small but rigorous autograd engine + a `nn` module on top that's
expressive enough to train a real transformer.  No PyTorch, no JAX,
no compiled kernels -- the whole library is ~1000 lines of NumPy.

Quick start:

    from nanograd import Tensor
    from nanograd.nn import Linear, Sequential
    from nanograd.optim import Adam

    model = Sequential(Linear(2, 16), ReLU(), Linear(16, 1))
    opt = Adam(model.parameters(), lr=0.01)

    for step in range(1000):
        x, y = ...                     # ndarray inputs
        pred = model(Tensor(x))
        loss = ((pred - Tensor(y)) ** 2).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
"""
from nanograd.tensor import Tensor

__all__ = ["Tensor"]
__version__ = "0.1.0"
