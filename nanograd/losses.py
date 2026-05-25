"""Loss functions built on the autograd ops."""
from __future__ import annotations

import numpy as np

from nanograd.tensor import Tensor


def cross_entropy(logits: Tensor, target_indices: np.ndarray) -> Tensor:
    """Standard categorical cross-entropy.

    `logits`: (..., V) unnormalized class scores.
    `target_indices`: numpy int array shape (...), with class indices in [0, V).

    Returns the mean negative log-likelihood over the leading dims.
    """
    log_probs = logits.log_softmax(axis=-1)
    # Need to gather the column of log_probs corresponding to target.
    # Implement directly to keep autograd correct.
    return _nll_loss(log_probs, target_indices)


def _nll_loss(log_probs: Tensor, target_indices: np.ndarray) -> Tensor:
    """Negative log-likelihood given pre-computed log-probabilities.

    log_probs: shape (..., V).  target_indices: shape (...) integers.
    """
    idx = target_indices.astype(np.int64)
    # Gather along the last axis
    flat_lp = log_probs.data.reshape(-1, log_probs.data.shape[-1])
    flat_idx = idx.reshape(-1)
    gathered = flat_lp[np.arange(flat_lp.shape[0]), flat_idx]
    nll_data = -np.mean(gathered)

    out = Tensor(nll_data, _prev=(log_probs,), _op="nll")

    log_probs_local = log_probs
    target = flat_idx
    flat_shape = flat_lp.shape

    def _backward():
        # d nll / d log_prob_{n,k} = -1/N if k == target[n] else 0
        grad_flat = np.zeros(flat_shape)
        grad_flat[np.arange(flat_shape[0]), target] = -1.0 / flat_shape[0]
        # out.grad is a scalar (or compatible).  Multiply through.
        grad = grad_flat.reshape(log_probs_local.data.shape) * out.grad
        if log_probs_local.grad is None:
            log_probs_local.grad = grad
        else:
            log_probs_local.grad = log_probs_local.grad + grad
    out._backward = _backward
    return out


def mse_loss(pred: Tensor, target: Tensor | np.ndarray) -> Tensor:
    """Mean squared error."""
    if not isinstance(target, Tensor):
        target = Tensor(target)
    diff = pred - target
    return (diff * diff).mean()
