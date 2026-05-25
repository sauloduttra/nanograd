"""Neural-network building blocks on top of the Tensor + ops core.

Mirrors PyTorch's nn.Module API closely: subclass Module, register
parameters via attribute assignment, override forward().
"""
from __future__ import annotations

import math
from typing import Iterable

import numpy as np

from nanograd.ops import _matmul, log_softmax, softmax
from nanograd.tensor import Tensor


# ===================================================================
#  Base Module
# ===================================================================

class Module:
    """Base class.  Tracks Tensor attributes as parameters and Module
    attributes as children."""

    def __init__(self) -> None:
        self._params: dict[str, Tensor] = {}
        self._modules: dict[str, "Module"] = {}

    def __setattr__(self, name: str, value) -> None:
        if isinstance(value, Tensor) and value.requires_grad:
            # Need _params dict to exist before first use
            if "_params" not in self.__dict__:
                object.__setattr__(self, "_params", {})
            self._params[name] = value
        elif isinstance(value, Module):
            if "_modules" not in self.__dict__:
                object.__setattr__(self, "_modules", {})
            self._modules[name] = value
        object.__setattr__(self, name, value)

    def parameters(self) -> list[Tensor]:
        params = list(self._params.values())
        for m in self._modules.values():
            params.extend(m.parameters())
        return params

    def zero_grad(self) -> None:
        for p in self.parameters():
            p.zero_grad()

    def forward(self, *args, **kwargs):
        raise NotImplementedError

    def __call__(self, *args, **kwargs):
        return self.forward(*args, **kwargs)


# ===================================================================
#  Linear
# ===================================================================

class Linear(Module):
    """y = x @ W + b   (with PyTorch-style Kaiming-uniform init)."""

    def __init__(self, in_features: int, out_features: int, bias: bool = True) -> None:
        super().__init__()
        # Kaiming uniform init: bound = 1 / sqrt(fan_in)
        bound = 1.0 / math.sqrt(in_features)
        self.weight = Tensor(
            np.random.uniform(-bound, bound, (in_features, out_features)),
            requires_grad=True,
        )
        if bias:
            self.bias = Tensor(np.zeros((out_features,)), requires_grad=True)
        else:
            self.bias = None  # type: ignore[assignment]

    def forward(self, x: Tensor) -> Tensor:
        out = _matmul(x, self.weight)
        if self.bias is not None:
            out = out + self.bias
        return out


# ===================================================================
#  LayerNorm
# ===================================================================

class LayerNorm(Module):
    """LayerNorm over the last dimension: y = (x - mean) / sqrt(var + eps) * gamma + beta."""

    def __init__(self, dim: int, eps: float = 1e-5) -> None:
        super().__init__()
        self.eps = eps
        self.gamma = Tensor(np.ones((dim,)), requires_grad=True)
        self.beta  = Tensor(np.zeros((dim,)), requires_grad=True)

    def forward(self, x: Tensor) -> Tensor:
        mu = x.mean(axis=-1, keepdims=True)
        var = ((x - mu) ** 2).mean(axis=-1, keepdims=True)
        x_hat = (x - mu) / (var + self.eps) ** 0.5
        return x_hat * self.gamma + self.beta


# ===================================================================
#  Embedding
# ===================================================================

class Embedding(Module):
    """Lookup table: takes integer indices, returns dense vectors."""

    def __init__(self, num_embeddings: int, embedding_dim: int) -> None:
        super().__init__()
        # Standard nn.Embedding init: N(0, 1) is fine for small models
        self.weight = Tensor(
            np.random.randn(num_embeddings, embedding_dim) * 0.02,
            requires_grad=True,
        )

    def forward(self, idx: np.ndarray) -> Tensor:
        """`idx` is a NumPy integer array (any shape).  Output has shape
        idx.shape + (embedding_dim,)."""
        if isinstance(idx, Tensor):
            idx = idx.data.astype(np.int64)
        out_data = self.weight.data[idx]
        out = Tensor(out_data, _prev=(self.weight,), _op="embedding")

        # Custom backward: scatter-add gradients to selected rows.
        weight = self.weight
        idx_local = idx

        def _backward():
            if weight.grad is None:
                weight.grad = np.zeros_like(weight.data)
            np.add.at(weight.grad, idx_local, out.grad)
        out._backward = _backward
        return out


# ===================================================================
#  Multi-head self-attention
# ===================================================================

class MultiHeadAttention(Module):
    """Standard causal multi-head self-attention.

    Shape contract: input is `(B, T, D)`.  Splits D into n_heads of
    size D/n_heads, runs scaled dot-product attention with a causal
    mask, concatenates heads and projects back to D.
    """

    def __init__(self, d_model: int, n_heads: int) -> None:
        super().__init__()
        assert d_model % n_heads == 0
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_head = d_model // n_heads

        self.qkv  = Linear(d_model, 3 * d_model, bias=False)
        self.proj = Linear(d_model, d_model)

    def forward(self, x: Tensor) -> Tensor:
        B, T, D = x.data.shape
        H, Dh = self.n_heads, self.d_head

        qkv = self.qkv(x)  # (B, T, 3D)
        # Split into q, k, v each (B, T, D), then reshape to (B, H, T, Dh)
        q_data, k_data, v_data = np.split(qkv.data, 3, axis=-1)

        # The split creates new tensors that share backward through qkv.
        # We rebuild the splits as nanograd ops via slicing-and-reshape.
        # Simpler: use one matmul per head via reshape on qkv result.
        qkv_reshaped = qkv.reshape(B, T, 3, H, Dh).transpose(2, 0, 3, 1, 4)
        # qkv_reshaped[i] has shape (B, H, T, Dh)
        # We extract q, k, v via 3 separate ops:
        q = _select_axis0(qkv_reshaped, 0)
        k = _select_axis0(qkv_reshaped, 1)
        v = _select_axis0(qkv_reshaped, 2)

        # Scaled dot-product attention with causal mask.
        # scores: (B, H, T, T)
        kT = k.transpose(0, 1, 3, 2)
        scores = (q @ kT) * (1.0 / math.sqrt(self.d_head))

        # Apply causal mask: positions where j > i become -inf.
        mask = _causal_mask(T)
        scores = _add_mask(scores, mask)

        attn = scores.softmax(axis=-1)
        # context: (B, H, T, Dh)
        ctx = attn @ v
        # merge heads: (B, T, D)
        ctx = ctx.transpose(0, 2, 1, 3).reshape(B, T, D)
        return self.proj(ctx)


def _select_axis0(t: Tensor, index: int) -> Tensor:
    """Select t[index] along axis 0 with autograd."""
    out_data = t.data[index]
    out = Tensor(out_data, _prev=(t,), _op=f"select[{index}]")

    def _backward():
        if t.grad is None:
            t.grad = np.zeros_like(t.data)
        t.grad[index] += out.grad
    out._backward = _backward
    return out


_causal_mask_cache: dict[int, np.ndarray] = {}


def _causal_mask(T: int) -> np.ndarray:
    """Lower-triangular mask of zeros with -inf above the diagonal."""
    if T not in _causal_mask_cache:
        m = np.zeros((T, T))
        m[np.triu_indices(T, k=1)] = -np.inf
        _causal_mask_cache[T] = m
    return _causal_mask_cache[T]


def _add_mask(scores: Tensor, mask: np.ndarray) -> Tensor:
    """Add a constant (non-grad) mask to scores."""
    out = Tensor(scores.data + mask, _prev=(scores,), _op="add_mask")

    def _backward():
        # mask is constant -> its grad is zero, scores receives all
        if scores.grad is None:
            scores.grad = np.zeros_like(scores.data)
        scores.grad += out.grad
    out._backward = _backward
    return out


# ===================================================================
#  Transformer block (Pre-LN)
# ===================================================================

class TransformerBlock(Module):
    """Pre-LayerNorm transformer block (the modern standard)."""

    def __init__(self, d_model: int, n_heads: int, d_ff: int) -> None:
        super().__init__()
        self.ln1 = LayerNorm(d_model)
        self.attn = MultiHeadAttention(d_model, n_heads)
        self.ln2 = LayerNorm(d_model)
        self.ff1 = Linear(d_model, d_ff)
        self.ff2 = Linear(d_ff, d_model)

    def forward(self, x: Tensor) -> Tensor:
        x = x + self.attn(self.ln1(x))
        h = self.ff2(self.ff1(self.ln2(x)).relu())
        return x + h


# ===================================================================
#  Sequential + activations
# ===================================================================

class Sequential(Module):
    def __init__(self, *layers: Module) -> None:
        super().__init__()
        for i, layer in enumerate(layers):
            setattr(self, f"layer_{i}", layer)
        self._layers = layers

    def forward(self, x: Tensor) -> Tensor:
        for layer in self._layers:
            x = layer(x)
        return x


class ReLU(Module):
    def forward(self, x: Tensor) -> Tensor: return x.relu()


class Sigmoid(Module):
    def forward(self, x: Tensor) -> Tensor: return x.sigmoid()


class Tanh(Module):
    def forward(self, x: Tensor) -> Tensor: return x.tanh()
