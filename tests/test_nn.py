"""Sanity tests for the nn modules + loss + optimizer integration."""
from __future__ import annotations

import numpy as np
import pytest

from nanograd import Tensor
from nanograd.losses import cross_entropy, mse_loss
from nanograd.nn import (
    Embedding,
    LayerNorm,
    Linear,
    MultiHeadAttention,
    ReLU,
    Sequential,
    TransformerBlock,
)
from nanograd.optim import SGD, Adam


# ===================================================================
#  Linear
# ===================================================================

def test_linear_forward_shape():
    layer = Linear(in_features=4, out_features=8)
    x = Tensor(np.random.randn(3, 4))
    y = layer(x)
    assert y.shape == (3, 8)


def test_linear_parameters_count():
    layer = Linear(4, 8)
    params = layer.parameters()
    assert len(params) == 2  # weight + bias
    assert params[0].data.shape == (4, 8)
    assert params[1].data.shape == (8,)


def test_linear_backward_populates_weight_grad():
    layer = Linear(4, 2)
    x = Tensor(np.random.randn(3, 4))
    loss = layer(x).sum()
    loss.backward()
    assert layer.weight.grad is not None
    assert layer.weight.grad.shape == layer.weight.data.shape


# ===================================================================
#  LayerNorm
# ===================================================================

def test_layernorm_normalizes_to_unit_variance():
    ln = LayerNorm(dim=16)
    x = Tensor(np.random.randn(5, 16) * 3 + 7)  # mean ~7, std ~3
    y = ln(x)
    # After LN, each row should have mean ~0 and var ~1
    assert np.abs(y.data.mean(axis=-1)).max() < 1e-6
    assert np.abs(y.data.var(axis=-1) - 1.0).max() < 1e-3


# ===================================================================
#  Embedding
# ===================================================================

def test_embedding_forward_shape():
    emb = Embedding(num_embeddings=20, embedding_dim=8)
    idx = np.array([[1, 5, 0], [2, 3, 4]])
    out = emb(idx)
    assert out.shape == (2, 3, 8)


def test_embedding_backward_accumulates_per_index():
    """If the same index appears twice, the gradient must be summed."""
    emb = Embedding(10, 4)
    idx = np.array([3, 3, 7])     # index 3 appears twice
    out = emb(idx)
    loss = out.sum()
    loss.backward()
    # The row for index 3 should have 2x the grad magnitude of row 7
    g3 = emb.weight.grad[3]
    g7 = emb.weight.grad[7]
    assert np.allclose(g3, 2.0 * g7)
    # Untouched rows have no grad
    assert np.all(emb.weight.grad[0] == 0)
    assert np.all(emb.weight.grad[1] == 0)


# ===================================================================
#  Multi-head attention
# ===================================================================

def test_attention_forward_shape_preserved():
    mha = MultiHeadAttention(d_model=16, n_heads=4)
    x = Tensor(np.random.randn(2, 6, 16))
    y = mha(x)
    assert y.shape == (2, 6, 16)


def test_attention_is_causal():
    """For a causal mask, the output at position t should depend ONLY on
    positions 0..t.  We perturb position t+1 of the input and verify the
    output at position t doesn't change."""
    np.random.seed(0)
    mha = MultiHeadAttention(d_model=8, n_heads=2)
    x_data = np.random.randn(1, 4, 8)
    y1 = mha(Tensor(x_data)).data

    # Perturb position 2 (only positions 0..1 should be unchanged)
    x_data2 = x_data.copy()
    x_data2[0, 2] += 10.0
    y2 = mha(Tensor(x_data2)).data

    # Outputs at positions 0 and 1 should be UNCHANGED (causal mask works)
    assert np.allclose(y1[0, 0], y2[0, 0], atol=1e-9)
    assert np.allclose(y1[0, 1], y2[0, 1], atol=1e-9)
    # Position 2 onwards CAN change
    assert not np.allclose(y1[0, 2], y2[0, 2])


# ===================================================================
#  Cross-entropy loss
# ===================================================================

def test_cross_entropy_perfect_prediction():
    """Logits that strongly favor the correct class -> near-zero loss."""
    logits_data = np.array([
        [10.0, 0.0, 0.0],
        [0.0, 10.0, 0.0],
    ])
    target = np.array([0, 1])
    loss = cross_entropy(Tensor(logits_data), target)
    assert loss.item() < 0.01


def test_cross_entropy_uniform_logits():
    """Uniform logits -> loss = log(V) for V classes."""
    V = 5
    logits = np.zeros((10, V))
    target = np.random.randint(0, V, size=(10,))
    loss = cross_entropy(Tensor(logits), target)
    assert np.isclose(loss.item(), np.log(V), atol=1e-9)


def test_cross_entropy_backward_runs():
    logits = Tensor(np.random.randn(4, 5), requires_grad=True)
    target = np.array([0, 2, 1, 4])
    loss = cross_entropy(logits, target)
    loss.backward()
    assert logits.grad.shape == logits.data.shape


# ===================================================================
#  Sequential + Optimizers
# ===================================================================

def test_sequential_trains_xor():
    """End-to-end smoke test: train a 2-hidden-unit MLP on XOR.  After
    1000 steps with Adam the loss should be < 0.05."""
    np.random.seed(42)
    X = np.array([[0, 0], [0, 1], [1, 0], [1, 1]], dtype=np.float64)
    y = np.array([[0], [1], [1], [0]], dtype=np.float64)

    model = Sequential(Linear(2, 8), ReLU(), Linear(8, 1))
    opt = Adam(model.parameters(), lr=0.05)

    for _ in range(1000):
        pred = model(Tensor(X))
        loss = mse_loss(pred, Tensor(y))
        opt.zero_grad()
        loss.backward()
        opt.step()

    assert loss.item() < 0.05, f"XOR didn't converge: final loss {loss.item():.4f}"


def test_sgd_with_momentum_decreases_loss():
    """Fit a deterministic linear regression: y = Xw_true + small noise.
    With the true target reachable, even 200 SGD steps must drive
    loss well below initial."""
    np.random.seed(0)
    X_np = np.random.randn(20, 4)
    w_true = np.random.randn(4, 1)
    y_np = X_np @ w_true + 0.01 * np.random.randn(20, 1)

    layer = Linear(4, 1)
    opt = SGD(layer.parameters(), lr=0.01, momentum=0.9)
    X = Tensor(X_np)
    y = Tensor(y_np)
    losses = []
    for _ in range(200):
        pred = layer(X)
        loss = mse_loss(pred, y)
        losses.append(loss.item())
        opt.zero_grad()
        loss.backward()
        opt.step()
    # Loss must come down by at least 10x  (target is reachable so this is easy)
    assert losses[-1] < 0.1 * losses[0], (
        f"SGD failed to fit linear regression: {losses[0]:.4f} -> {losses[-1]:.4f}")


def test_transformer_block_runs():
    """End-to-end forward + backward through a full Transformer block."""
    block = TransformerBlock(d_model=16, n_heads=4, d_ff=32)
    x = Tensor(np.random.randn(2, 5, 16))
    y = block(x)
    loss = y.sum()
    loss.backward()
    # All parameters should have gradients
    for p in block.parameters():
        assert p.grad is not None
        assert p.grad.shape == p.data.shape
