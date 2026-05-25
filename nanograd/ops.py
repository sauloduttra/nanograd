"""Forward + backward implementations for every primitive op.

Each function:
  - performs the NumPy computation,
  - allocates an output Tensor whose `_prev` records the inputs,
  - installs a `_backward` closure that accumulates `.grad` on each
    input using the chain rule.

Broadcasting rule: the upstream gradient may have a different shape
than the input.  We call `_unbroadcast` (in tensor.py) to sum away
the axes that were broadcast against.
"""
from __future__ import annotations

import numpy as np

from nanograd.tensor import Tensor, _unbroadcast


# ===================================================================
#  Helpers
# ===================================================================

def _ensure(x) -> Tensor:
    return x if isinstance(x, Tensor) else Tensor(x)


def _accumulate(t: Tensor, grad: np.ndarray) -> None:
    """Add `grad` (already shape-corrected) to `t.grad`.

    Tensors that aren't `requires_grad` and have no upstream `_prev`
    don't strictly need a grad, but we still need one if they're an
    interior node of the graph (someone else's grad accumulates here)."""
    if t.grad is None:
        t.grad = grad.copy()
    else:
        t.grad = t.grad + grad


# ===================================================================
#  Element-wise binary ops
# ===================================================================

def _add(a: Tensor, b) -> Tensor:
    b = _ensure(b)
    out = Tensor(a.data + b.data, _prev=(a, b), _op="add")

    def _backward():
        if a.grad is not None or a.requires_grad or a._prev:
            _accumulate(a, _unbroadcast(out.grad, a.data.shape))
        if b.grad is not None or b.requires_grad or b._prev:
            _accumulate(b, _unbroadcast(out.grad, b.data.shape))
    out._backward = _backward
    return out


def _sub(a: Tensor, b) -> Tensor:
    b = _ensure(b)
    out = Tensor(a.data - b.data, _prev=(a, b), _op="sub")

    def _backward():
        _accumulate(a, _unbroadcast(out.grad, a.data.shape))
        _accumulate(b, _unbroadcast(-out.grad, b.data.shape))
    out._backward = _backward
    return out


def _mul(a: Tensor, b) -> Tensor:
    b = _ensure(b)
    out = Tensor(a.data * b.data, _prev=(a, b), _op="mul")

    def _backward():
        _accumulate(a, _unbroadcast(out.grad * b.data, a.data.shape))
        _accumulate(b, _unbroadcast(out.grad * a.data, b.data.shape))
    out._backward = _backward
    return out


def _div(a: Tensor, b) -> Tensor:
    b = _ensure(b)
    out = Tensor(a.data / b.data, _prev=(a, b), _op="div")

    def _backward():
        _accumulate(a, _unbroadcast(out.grad / b.data, a.data.shape))
        _accumulate(b, _unbroadcast(-out.grad * a.data / (b.data * b.data), b.data.shape))
    out._backward = _backward
    return out


def _pow(a: Tensor, p: float) -> Tensor:
    """Power by a constant scalar exponent."""
    assert isinstance(p, (int, float)), "Tensor ** Tensor not supported"
    out = Tensor(a.data ** p, _prev=(a,), _op=f"pow({p})")

    def _backward():
        _accumulate(a, out.grad * p * (a.data ** (p - 1)))
    out._backward = _backward
    return out


def _neg(a: Tensor) -> Tensor:
    out = Tensor(-a.data, _prev=(a,), _op="neg")

    def _backward():
        _accumulate(a, -out.grad)
    out._backward = _backward
    return out


# ===================================================================
#  Matrix multiplication
# ===================================================================

def _matmul(a: Tensor, b: Tensor) -> Tensor:
    out = Tensor(a.data @ b.data, _prev=(a, b), _op="matmul")

    def _backward():
        # NumPy matmul broadcasts batch dimensions.  Use np.swapaxes so
        # the transpose only affects the last two dims even with batch.
        bT = np.swapaxes(b.data, -1, -2)
        aT = np.swapaxes(a.data, -1, -2)
        grad_a = out.grad @ bT
        grad_b = aT @ out.grad
        # Sum away any extra leading batch dims that arose from
        # broadcasting matmul.
        _accumulate(a, _unbroadcast(grad_a, a.data.shape))
        _accumulate(b, _unbroadcast(grad_b, b.data.shape))
    out._backward = _backward
    return out


# ===================================================================
#  Reductions
# ===================================================================

def _sum(a: Tensor, axis=None, keepdims: bool = False) -> Tensor:
    out_data = a.data.sum(axis=axis, keepdims=keepdims)
    out = Tensor(out_data, _prev=(a,), _op="sum")

    def _backward():
        g = out.grad
        if not keepdims and axis is not None:
            ax = (axis,) if isinstance(axis, int) else tuple(axis)
            for axe in sorted([x if x >= 0 else x + a.data.ndim for x in ax]):
                g = np.expand_dims(g, axis=axe)
        _accumulate(a, np.broadcast_to(g, a.data.shape).copy())
    out._backward = _backward
    return out


def _mean(a: Tensor, axis=None, keepdims: bool = False) -> Tensor:
    out_data = a.data.mean(axis=axis, keepdims=keepdims)
    out = Tensor(out_data, _prev=(a,), _op="mean")

    if axis is None:
        n = a.data.size
    else:
        ax = (axis,) if isinstance(axis, int) else tuple(axis)
        n = int(np.prod([a.data.shape[i] for i in ax]))

    def _backward():
        g = out.grad / n
        if not keepdims and axis is not None:
            ax_local = (axis,) if isinstance(axis, int) else tuple(axis)
            for axe in sorted([x if x >= 0 else x + a.data.ndim for x in ax_local]):
                g = np.expand_dims(g, axis=axe)
        _accumulate(a, np.broadcast_to(g, a.data.shape).copy())
    out._backward = _backward
    return out


# ===================================================================
#  Elementwise unary
# ===================================================================

def _exp(a: Tensor) -> Tensor:
    out_data = np.exp(a.data)
    out = Tensor(out_data, _prev=(a,), _op="exp")

    def _backward():
        _accumulate(a, out.grad * out_data)
    out._backward = _backward
    return out


def _log(a: Tensor) -> Tensor:
    out = Tensor(np.log(a.data), _prev=(a,), _op="log")

    def _backward():
        _accumulate(a, out.grad / a.data)
    out._backward = _backward
    return out


def _relu(a: Tensor) -> Tensor:
    mask = a.data > 0
    out = Tensor(a.data * mask, _prev=(a,), _op="relu")

    def _backward():
        _accumulate(a, out.grad * mask)
    out._backward = _backward
    return out


def _sigmoid(a: Tensor) -> Tensor:
    s = 1.0 / (1.0 + np.exp(-a.data))
    out = Tensor(s, _prev=(a,), _op="sigmoid")

    def _backward():
        _accumulate(a, out.grad * s * (1.0 - s))
    out._backward = _backward
    return out


def _tanh(a: Tensor) -> Tensor:
    t = np.tanh(a.data)
    out = Tensor(t, _prev=(a,), _op="tanh")

    def _backward():
        _accumulate(a, out.grad * (1 - t * t))
    out._backward = _backward
    return out


# ===================================================================
#  Softmax and log-softmax (numerically stable)
# ===================================================================

def _log_softmax(a: Tensor, axis: int = -1) -> Tensor:
    """log(softmax(x)) computed in a numerically stable way:
      log_softmax(x) = x - max(x) - log(sum(exp(x - max(x))))
    """
    x = a.data
    x_shift = x - x.max(axis=axis, keepdims=True)
    log_sum_exp = np.log(np.exp(x_shift).sum(axis=axis, keepdims=True))
    log_sm = x_shift - log_sum_exp
    softmax = np.exp(log_sm)
    out = Tensor(log_sm, _prev=(a,), _op="log_softmax")

    def _backward():
        # d(log_softmax)/dx = I - softmax.  Jacobian-vector product:
        #   grad_in = grad_out - softmax * sum(grad_out, axis)
        g = out.grad
        sum_g = g.sum(axis=axis, keepdims=True)
        _accumulate(a, g - softmax * sum_g)
    out._backward = _backward
    return out


def _softmax(a: Tensor, axis: int = -1) -> Tensor:
    x = a.data
    x_shift = x - x.max(axis=axis, keepdims=True)
    e = np.exp(x_shift)
    s = e / e.sum(axis=axis, keepdims=True)
    out = Tensor(s, _prev=(a,), _op="softmax")

    def _backward():
        # d(softmax)/dx Jacobian-vector product: g_in = s * (g_out - sum(s*g_out))
        g = out.grad
        sum_sg = (s * g).sum(axis=axis, keepdims=True)
        _accumulate(a, s * (g - sum_sg))
    out._backward = _backward
    return out


# ===================================================================
#  Shape ops
# ===================================================================

def _reshape(a: Tensor, *shape) -> Tensor:
    if len(shape) == 1 and isinstance(shape[0], (tuple, list)):
        shape = tuple(shape[0])
    out = Tensor(a.data.reshape(shape), _prev=(a,), _op="reshape")

    def _backward():
        _accumulate(a, out.grad.reshape(a.data.shape))
    out._backward = _backward
    return out


def _transpose(a: Tensor, *axes) -> Tensor:
    if not axes:
        axes = None
    out = Tensor(a.data.transpose(axes), _prev=(a,), _op="transpose")

    def _backward():
        if axes is None:
            _accumulate(a, out.grad.transpose())
        else:
            # Inverse permutation
            inv = [0] * len(axes)
            for i, ax in enumerate(axes):
                inv[ax] = i
            _accumulate(a, out.grad.transpose(tuple(inv)))
    out._backward = _backward
    return out


# ===================================================================
#  Bind to Tensor
# ===================================================================

# Arithmetic
Tensor.__add__  = lambda self, other: _add(self, other)
Tensor.__radd__ = lambda self, other: _add(self, other)
Tensor.__sub__  = lambda self, other: _sub(self, other)
Tensor.__rsub__ = lambda self, other: _sub(_ensure(other), self)
Tensor.__mul__  = lambda self, other: _mul(self, other)
Tensor.__rmul__ = lambda self, other: _mul(self, other)
Tensor.__truediv__  = lambda self, other: _div(self, other)
Tensor.__rtruediv__ = lambda self, other: _div(_ensure(other), self)
Tensor.__pow__  = lambda self, p: _pow(self, p)
Tensor.__neg__  = lambda self: _neg(self)
Tensor.__matmul__ = lambda self, other: _matmul(self, _ensure(other))

# Reductions
Tensor.sum  = lambda self, axis=None, keepdims=False: _sum(self, axis, keepdims)
Tensor.mean = lambda self, axis=None, keepdims=False: _mean(self, axis, keepdims)

# Element-wise unary
Tensor.exp     = lambda self: _exp(self)
Tensor.log     = lambda self: _log(self)
Tensor.relu    = lambda self: _relu(self)
Tensor.sigmoid = lambda self: _sigmoid(self)
Tensor.tanh    = lambda self: _tanh(self)
Tensor.softmax = lambda self, axis=-1: _softmax(self, axis)
Tensor.log_softmax = lambda self, axis=-1: _log_softmax(self, axis)

# Shape
Tensor.reshape   = lambda self, *shape: _reshape(self, *shape)
Tensor.transpose = lambda self, *axes: _transpose(self, *axes)


# Public module-level helpers (so users can write nanograd.exp(x), etc.)
def exp(t: Tensor)     -> Tensor: return _exp(t)
def log(t: Tensor)     -> Tensor: return _log(t)
def relu(t: Tensor)    -> Tensor: return _relu(t)
def sigmoid(t: Tensor) -> Tensor: return _sigmoid(t)
def tanh(t: Tensor)    -> Tensor: return _tanh(t)
def softmax(t: Tensor, axis: int = -1) -> Tensor: return _softmax(t, axis)
def log_softmax(t: Tensor, axis: int = -1) -> Tensor: return _log_softmax(t, axis)
def matmul(a: Tensor, b) -> Tensor: return _matmul(a, _ensure(b))
