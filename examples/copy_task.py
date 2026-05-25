"""Train a 1-layer transformer on the *copy task* in pure NumPy.

The task: given a random sequence of tokens, output the same sequence.

Why this task?  It's the simplest workload that requires attention:
to copy `x_t`, the model must learn to attend (causally) to position
`t` of the input.  Solving it from scratch -- with no PyTorch, no JAX
-- demonstrates that the autograd engine and attention block are both
genuinely correct.

Runs in ~30-60 seconds with the parameters below.
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np

from nanograd import Tensor
from nanograd.losses import cross_entropy
from nanograd.nn import Embedding, Linear, LayerNorm, TransformerBlock
from nanograd.optim import Adam


# ----- Hyperparameters ------------------------------------------------
VOCAB_SIZE = 10
SEQ_LEN    = 6
D_MODEL    = 24
N_HEADS    = 4
D_FF       = 48
N_EXAMPLES = 256
N_STEPS    = 1500
BATCH_SIZE = 32
LR         = 0.003
# ---------------------------------------------------------------------


class CopyModel:
    """Tiny transformer: embedding + positional + 1 block + output projection."""

    def __init__(self) -> None:
        self.tok_emb = Embedding(VOCAB_SIZE, D_MODEL)
        self.pos_emb = Embedding(SEQ_LEN, D_MODEL)
        self.block   = TransformerBlock(D_MODEL, N_HEADS, D_FF)
        self.ln_f    = LayerNorm(D_MODEL)
        self.head    = Linear(D_MODEL, VOCAB_SIZE)
        self._positions = np.arange(SEQ_LEN).astype(np.int64)

    def __call__(self, tokens: np.ndarray) -> Tensor:
        B, T = tokens.shape
        tok = self.tok_emb(tokens)                       # (B, T, D)
        pos = self.pos_emb(np.broadcast_to(self._positions, (B, T)))
        x = tok + pos
        x = self.block(x)
        x = self.ln_f(x)
        return self.head(x)                              # (B, T, V)

    def parameters(self):
        params = []
        for mod in (self.tok_emb, self.pos_emb, self.block, self.ln_f, self.head):
            params.extend(mod.parameters())
        return params


def main() -> None:
    np.random.seed(0)

    # Pre-generate the training data once
    X_train = np.random.randint(0, VOCAB_SIZE, size=(N_EXAMPLES, SEQ_LEN))
    Y_train = X_train.copy()                            # target == input (copy task)

    model = CopyModel()
    opt = Adam(model.parameters(), lr=LR)

    print(f"Training copy task: vocab={VOCAB_SIZE} seq_len={SEQ_LEN} "
          f"d_model={D_MODEL} n_heads={N_HEADS}")
    print(f"  examples={N_EXAMPLES}  batch={BATCH_SIZE}  steps={N_STEPS}  lr={LR}")
    print(f"  random-baseline loss ~ log(V) = {np.log(VOCAB_SIZE):.4f}")
    print()
    print("step   loss     accuracy (entire seq)")
    print("-" * 50)

    t0 = time.time()
    for step in range(N_STEPS):
        # Sample a mini-batch
        idx = np.random.choice(N_EXAMPLES, size=BATCH_SIZE, replace=False)
        xb = X_train[idx]
        yb = Y_train[idx]

        logits = model(xb)                              # (B, T, V)
        loss = cross_entropy(logits, yb)

        opt.zero_grad()
        loss.backward()
        opt.step()

        if step % 100 == 0 or step == N_STEPS - 1:
            preds = logits.data.argmax(axis=-1)          # (B, T)
            full_seq_acc = float(np.all(preds == yb, axis=1).mean())
            print(f"{step:5d}  {loss.item():.4f}   {full_seq_acc * 100:5.1f}%")

    elapsed = time.time() - t0
    print()
    print(f"Trained in {elapsed:.1f}s")

    # Final test on a held-out sample
    np.random.seed(99)
    test_seq = np.random.randint(0, VOCAB_SIZE, size=(1, SEQ_LEN))
    logits = model(test_seq)
    pred = logits.data.argmax(axis=-1)
    print(f"\nTest:    input  = {test_seq[0].tolist()}")
    print(f"         output = {pred[0].tolist()}")
    print(f"         match  = {(pred[0] == test_seq[0]).all()}")


if __name__ == "__main__":
    main()
