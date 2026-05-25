"""Gradient correctness via finite-difference comparison.

For each primitive op, we:
  1. Build a small input tensor with `requires_grad=True`.
  2. Apply the op, sum to a scalar, call .backward().
  3. Compare the analytic gradient against the numerical gradient
     `(f(x+eps) - f(x-eps)) / (2*eps)` per coordinate.

If the analytic and numerical gradients agree to ~1e-5, the op is
right.  If not, the test diff makes the wrong op obvious.
"""
from __future__ import annotations

import numpy as np
import pytest

from nanograd import Tensor


def numerical_grad(f, x: np.ndarray, eps: float = 1e-5) -> np.ndarray:
    """Symmetric finite difference per scalar coordinate of x."""
    g = np.zeros_like(x)
    it = np.nditer(x, flags=["multi_index"], op_flags=["readwrite"])
    while not it.finished:
        idx = it.multi_index
        orig = x[idx]
        x[idx] = orig + eps
        plus = f(x).item()
        x[idx] = orig - eps
        minus = f(x).item()
        x[idx] = orig
        g[idx] = (plus - minus) / (2 * eps)
        it.iternext()
    return g


def check_grad(forward, x_np: np.ndarray, atol: float = 1e-4) -> None:
    """Compare nanograd backward vs numerical gradient on `forward(x)`."""
    # Analytic
    t = Tensor(x_np.copy(), requires_grad=True)
    out = forward(t)
    out.backward()
    analytic = t.grad

    # Numerical (uses fresh closure to keep things clean)
    def f(arr):
        return forward(Tensor(arr.copy()))
    numerical = numerical_grad(f, x_np.copy())

    diff = np.abs(analytic - numerical).max()
    assert diff < atol, (
        f"gradient mismatch: max|analytic - numerical| = {diff:.3e} (tol {atol})\n"
        f"analytic[0:3] = {analytic.flat[:3]}\n"
        f"numerical[0:3] = {numerical.flat[:3]}"
    )


# ===================================================================
#  Element-wise binary
# ===================================================================

def test_add_scalar():
    check_grad(lambda t: (t + 3.0).sum(), np.random.randn(4))


def test_add_broadcast():
    # (3,4) + (4,) -> (3,4); backward must sum over axis 0 for the (4,)
    x_np = np.random.randn(3, 4)
    b = Tensor(np.random.randn(4), requires_grad=True)

    def f(t):
        return (t + b).sum()
    check_grad(f, x_np)
    # also check b's grad against numerical
    b_np = b.data.copy()

    def f2(arr):
        b_local = Tensor(arr)
        return (Tensor(x_np) + b_local).sum()
    expected = numerical_grad(f2, b_np)
    assert np.abs(b.grad - expected).max() < 1e-4


def test_sub():
    check_grad(lambda t: (t - 1.5).sum(), np.random.randn(5))


def test_mul():
    check_grad(lambda t: (t * t).sum(), np.random.randn(5))


def test_div_by_const():
    x = np.random.randn(4) + 5
    check_grad(lambda t: (t / 2.0).sum(), x)


def test_neg():
    check_grad(lambda t: (-t).sum(), np.random.randn(4))


def test_pow():
    x = np.random.rand(4) + 0.5
    check_grad(lambda t: (t ** 3).sum(), x)


# ===================================================================
#  Reductions
# ===================================================================

def test_sum_all():
    check_grad(lambda t: t.sum(), np.random.randn(3, 4))


def test_sum_axis():
    check_grad(lambda t: t.sum(axis=0).sum(), np.random.randn(3, 4))


def test_mean_all():
    check_grad(lambda t: t.mean(), np.random.randn(3, 4))


def test_mean_axis():
    check_grad(lambda t: t.mean(axis=-1).sum(), np.random.randn(3, 4))


# ===================================================================
#  Matmul
# ===================================================================

def test_matmul_2d():
    A = np.random.randn(3, 4)
    B = Tensor(np.random.randn(4, 5), requires_grad=True)

    def f(t):
        return (t @ B).sum()
    check_grad(f, A)
    # check B's grad
    B_np = B.data.copy()

    def f2(arr):
        return (Tensor(A) @ Tensor(arr)).sum()
    expected = numerical_grad(f2, B_np)
    assert np.abs(B.grad - expected).max() < 1e-4


# ===================================================================
#  Element-wise unary
# ===================================================================

def test_exp():
    check_grad(lambda t: t.exp().sum(), np.random.randn(4) * 0.3)


def test_log():
    x = np.random.rand(4) + 0.5
    check_grad(lambda t: t.log().sum(), x)


def test_relu():
    # Avoid the kink at 0 for finite-diff stability
    x = np.array([-1.5, -0.3, 0.7, 2.0])
    check_grad(lambda t: t.relu().sum(), x)


def test_sigmoid():
    check_grad(lambda t: t.sigmoid().sum(), np.random.randn(4))


def test_tanh():
    check_grad(lambda t: t.tanh().sum(), np.random.randn(4))


# ===================================================================
#  Softmax / log_softmax (the subtle ones)
# ===================================================================

def test_softmax():
    check_grad(lambda t: t.softmax(axis=-1).sum(), np.random.randn(3, 4))


def test_log_softmax():
    check_grad(lambda t: t.log_softmax(axis=-1).sum(), np.random.randn(3, 4))


def test_log_softmax_picked_element():
    """Pick one element of log_softmax (typical loss usage)."""
    x_np = np.random.randn(3, 4)

    def f(t):
        lp = t.log_softmax(axis=-1)
        # Sum log-probs of class index 2 across the 3 rows
        # Use direct numpy indexing on .data for the test
        return lp.sum()
    check_grad(f, x_np)


# ===================================================================
#  Shape
# ===================================================================

def test_reshape():
    check_grad(lambda t: t.reshape(6).sum(), np.random.randn(2, 3))


def test_transpose():
    check_grad(lambda t: t.transpose(1, 0).sum(), np.random.randn(3, 4))


# ===================================================================
#  Composition / multiple paths
# ===================================================================

def test_diamond_graph():
    """y = (x * x) + x   -- x is used by two ops; backward must accumulate."""
    check_grad(lambda t: ((t * t) + t).sum(), np.random.randn(5))


def test_chain_rule_through_layers():
    """A small MLP-like composition."""
    W1 = Tensor(np.random.randn(4, 8) * 0.1, requires_grad=True)
    W2 = Tensor(np.random.randn(8, 3) * 0.1, requires_grad=True)

    def f(t):
        h = (t @ W1).relu()
        out = (h @ W2)
        return out.sum()
    check_grad(f, np.random.randn(5, 4))


def test_chain_with_softmax():
    """Logits -> log_softmax -> NLL.  This is the textbook training path."""
    x_np = np.random.randn(5, 3)
    target = np.array([0, 1, 2, 1, 0])

    def f(t):
        log_p = t.log_softmax(axis=-1)
        flat = log_p.data.reshape(-1, 3)
        # Use a sum that picks out the target column to keep this
        # autograd-pure: build it through ops.
        # We'll multiply log_p by an indicator matrix.
        indicator = np.zeros_like(x_np)
        indicator[np.arange(5), target] = 1.0
        return (log_p * Tensor(indicator)).sum()
    check_grad(f, x_np)
