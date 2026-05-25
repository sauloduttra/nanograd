"""Train a 2-8-1 MLP on the XOR truth table with Adam.

This is the canonical "does your autograd work?" smoke test:
linearly inseparable, but a single hidden layer with ReLU + Adam
converges in ~500 steps.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np

from nanograd import Tensor
from nanograd.losses import mse_loss
from nanograd.nn import Linear, ReLU, Sequential
from nanograd.optim import Adam


def main() -> None:
    np.random.seed(42)
    X = np.array([[0, 0], [0, 1], [1, 0], [1, 1]], dtype=np.float64)
    y = np.array([[0], [1], [1], [0]], dtype=np.float64)

    model = Sequential(
        Linear(2, 8),
        ReLU(),
        Linear(8, 1),
    )
    opt = Adam(model.parameters(), lr=0.05)

    print("Step  |   Loss   |   Predictions")
    print("-" * 60)
    for step in range(1001):
        pred = model(Tensor(X))
        loss = mse_loss(pred, Tensor(y))
        opt.zero_grad()
        loss.backward()
        opt.step()
        if step % 100 == 0:
            preds_str = "  ".join(f"{p:+.3f}" for p in pred.data.flatten())
            print(f"{step:5d}  | {loss.item():.5f}  |  {preds_str}")

    print()
    final = model(Tensor(X)).data.flatten()
    expected = y.flatten()
    print("Final results:")
    for inp, pred_v, exp_v in zip(X, final, expected):
        ok = "ok" if abs(pred_v - exp_v) < 0.1 else "FAIL"
        print(f"  XOR({int(inp[0])}, {int(inp[1])}) = {pred_v:+.3f}  "
              f"(expected {int(exp_v)})  [{ok}]")


if __name__ == "__main__":
    main()
