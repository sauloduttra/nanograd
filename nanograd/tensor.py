"""The `Tensor` class -- a NumPy array that remembers how it was made.

Reverse-mode automatic differentiation works in two phases:

  1. **Forward pass.**  Every operation that involves a `requires_grad`
     tensor produces an output tensor that holds a closure (`_backward`)
     describing how to push the gradient *backwards* through that op.
     The output also keeps a list of its inputs (`_prev`) so we know
     the structure of the DAG.

  2. **Backward pass.**  Calling `.backward()` on the loss seeds its
     gradient with 1, then topologically sorts the DAG and runs each
     node's `_backward` in reverse order.  Each `_backward` adds to its
     inputs' `.grad` arrays using the chain rule.

This file contains only the Tensor data type + topological sort.  The
operations themselves live in `nanograd.ops` and bind methods onto
this class.
"""
from __future__ import annotations

from typing import Any

import numpy as np


def _unbroadcast(grad: np.ndarray, shape: tuple[int, ...]) -> np.ndarray:
    """Reduce `grad` (the upstream gradient) so it matches `shape`.

    NumPy broadcasts during the forward pass.  In the backward pass we
    must SUM over the axes that were broadcast against, so the gradient
    we add to the input has the same shape as the input.

    Example: forward did `a + b` with shapes (3, 4) + (4,) -> (3, 4).
    The upstream grad has shape (3, 4); the contribution to `b`'s grad
    must be summed over axis 0 to get back shape (4,).
    """
    # Sum away leading axes that the input didn't have
    while grad.ndim > len(shape):
        grad = grad.sum(axis=0)
    # Sum away axes where the input had size 1 (was broadcast)
    for i, dim in enumerate(shape):
        if dim == 1 and grad.shape[i] != 1:
            grad = grad.sum(axis=i, keepdims=True)
    return grad


class Tensor:
    """Lightweight tensor with autograd.

    Holds a NumPy array and (optionally) a gradient.  Operations on
    Tensors build a computational graph that .backward() walks in
    reverse topological order.
    """

    __slots__ = ("data", "grad", "requires_grad", "_backward", "_prev", "_op")

    def __init__(self, data, requires_grad: bool = False,
                 _prev: tuple = (), _op: str = "") -> None:
        if isinstance(data, Tensor):
            data = data.data
        self.data: np.ndarray = np.asarray(data, dtype=np.float64)
        self.grad: np.ndarray | None = None
        self.requires_grad: bool = requires_grad
        # Default backward: no-op.  Ops install their own closures.
        self._backward = lambda: None
        self._prev: tuple[Tensor, ...] = _prev
        self._op: str = _op

    # ------------------------------------------------------------------
    #  Backward pass
    # ------------------------------------------------------------------

    def backward(self, grad: np.ndarray | float | None = None) -> None:
        """Compute gradients of every `requires_grad` ancestor of `self`.

        Called typically on a scalar loss with no explicit grad (defaults
        to 1).  After this returns, every leaf with `requires_grad=True`
        has its `.grad` populated.
        """
        # Build the topological order of nodes reachable from self
        topo: list[Tensor] = []
        visited: set[int] = set()

        def build(node: Tensor) -> None:
            if id(node) in visited:
                return
            visited.add(id(node))
            for parent in node._prev:
                build(parent)
            topo.append(node)

        build(self)

        # Seed gradient on the output
        if grad is None:
            if self.data.size != 1:
                raise RuntimeError(
                    "backward() requires an explicit gradient when the output "
                    "is not a scalar (got shape " + str(self.data.shape) + ")")
            self.grad = np.ones_like(self.data)
        else:
            self.grad = np.asarray(grad, dtype=np.float64)
            if self.grad.shape != self.data.shape:
                # Allow seeding a scalar grad on a scalar tensor
                self.grad = np.broadcast_to(self.grad, self.data.shape).copy()

        # Initialize grad on every interior node (zero) so the closures
        # can accumulate by addition.
        for node in topo:
            if node is self:
                continue
            if node.grad is None:
                node.grad = np.zeros_like(node.data)

        # Walk the topo order in reverse and call each node's backward
        for node in reversed(topo):
            node._backward()

    def zero_grad(self) -> None:
        self.grad = None

    # ------------------------------------------------------------------
    #  Convenience
    # ------------------------------------------------------------------

    @property
    def shape(self) -> tuple[int, ...]:
        return self.data.shape

    @property
    def ndim(self) -> int:
        return self.data.ndim

    @property
    def T(self) -> "Tensor":
        return self.transpose()

    def numpy(self) -> np.ndarray:
        return self.data

    def item(self) -> float:
        if self.data.size != 1:
            raise ValueError("item() only valid on scalar tensors")
        return float(self.data.reshape(()))

    def detach(self) -> "Tensor":
        """Return a new Tensor that shares data but is detached from the graph."""
        return Tensor(self.data, requires_grad=False)

    def __repr__(self) -> str:
        rg = ", requires_grad=True" if self.requires_grad else ""
        return f"Tensor(shape={self.data.shape}{rg}, op={self._op or '<leaf>'})"


# The arithmetic / shape operations live in nanograd.ops; they install
# themselves as methods on Tensor.  Importing here triggers that binding.
from nanograd import ops  # noqa: E402  (import after class definition is intentional)
_ = ops  # silence linters
