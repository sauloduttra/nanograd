# nanograd

A reverse-mode automatic differentiation engine in **~1000 lines of pure
NumPy**, plus a `nn` module rich enough to train a real transformer
end-to-end.  No PyTorch, no JAX, no compiled kernels.

```
$ pytest tests/                  ->  39 passed in 0.24s

$ python examples/xor.py
   100  | 0.00000  |  -0.001  +0.997  +1.000  -0.001        (XOR solved)

$ python examples/copy_task.py
   100   loss=0.019   accuracy=100.0%                       (transformer copy task)
  1499   loss=0.0002  accuracy=100.0%                       (4 seconds total)
  Test:   input  = [1, 3, 9, 8, 9, 8]
          output = [1, 3, 9, 8, 9, 8]   match=True
```

Every primitive op is checked against finite-difference gradients
(`tol=1e-4`).  If autograd is wrong, the tests fail loudly with
coordinate-level diff -- no silent miscomputed gradients.

## Why this exists

Most engineers can call `loss.backward()`.  Far fewer can explain what
happens between that call and `optimizer.step()`.  This repo is the
**explicit version**: every gradient is computed by hand and tested
against finite differences, so you can read the chain rule directly off
the source.

The library is also expressive enough to train a real (small)
transformer in pure NumPy in under a minute.

## The autograd engine

Reverse-mode AD works in two phases:

### Phase 1 -- forward pass

Every op that touches a `requires_grad=True` tensor produces an output
that remembers:
  - the inputs it came from (`_prev`),
  - a closure `_backward()` that pushes gradient *into those inputs*
    using the chain rule.

Example, addition:

```python
def _add(a, b):
    out = Tensor(a.data + b.data, _prev=(a, b))

    def _backward():
        a.grad += unbroadcast(out.grad, a.shape)   # d(a+b)/da = 1
        b.grad += unbroadcast(out.grad, b.shape)   # d(a+b)/db = 1
    out._backward = _backward
    return out
```

### Phase 2 -- backward pass

Calling `loss.backward()`:

1. **Topological sort** the computational DAG reachable from `loss`.
2. Seed `loss.grad = 1` (assumes scalar loss).
3. Walk the sorted list **in reverse** and call each node's `_backward`.
   Each call adds to its inputs' `.grad` arrays.

That's the whole engine.  Look at `nanograd/tensor.py::backward()` --
about 25 lines of real code.

### Broadcasting -- the part that bites everyone

NumPy broadcasts shapes in the forward pass (e.g. `(3, 4) + (4,) -> (3, 4)`).
The upstream gradient at the output has shape `(3, 4)`, but the
contribution to the `(4,)` input must have shape `(4,)`.

The `_unbroadcast` helper sums the upstream gradient along the axes
that were broadcast against.  Every binary op uses it.  Getting this
wrong is the #1 source of silently-wrong gradients in homemade
autograd engines -- the included tests pin this down for every op.

## The nn module

```
Module        -- base class, tracks parameters and child modules
Linear        -- y = x @ W + b  with Kaiming-uniform init
LayerNorm     -- (x - mean) / sqrt(var + eps) * gamma + beta
Embedding     -- index-to-vector lookup, gradient scatter-adds per index
MultiHeadAttention  -- causal, scaled dot-product attention
TransformerBlock     -- Pre-LayerNorm transformer (modern standard)
Sequential, ReLU, Sigmoid, Tanh
```

Plus losses (`mse_loss`, `cross_entropy`) and optimizers (`SGD` with
optional Polyak momentum, `Adam` with bias correction).

### Attention done right

Multi-head attention is implemented as a composition of `matmul`,
`reshape`, `transpose`, `softmax`, and an additive causal mask.
Because softmax has its own (numerically stable, jacobian-vector-product)
backward op, the entire attention block gets correct gradients **without
any per-block backward code**.  See `nanograd/nn.py::MultiHeadAttention`.

The causal mask is enforced by *adding* `-inf` to scores at positions
`j > i` before the softmax -- the standard trick.  The "causal" test
verifies this: perturbing the input at position `t+1` does not change
the output at position `t`.

## Tests (39/39 passing in 0.24s)

The most important file is `tests/test_autograd.py`.  For **every**
primitive operation, it:

1. Constructs a small input with `requires_grad=True`,
2. Applies the op, sums to a scalar, calls `.backward()`,
3. Computes a coordinate-wise numerical gradient with symmetric finite
   differences `(f(x+eps) - f(x-eps)) / (2*eps)`,
4. Asserts `max|analytic - numerical| < 1e-4`.

```
test_add_scalar              test_neg            test_log
test_add_broadcast           test_pow            test_relu
test_sub                     test_sum_all        test_sigmoid
test_mul                     test_sum_axis       test_tanh
test_div_by_const            test_mean_all       test_softmax
test_matmul_2d               test_mean_axis      test_log_softmax
test_exp                     test_reshape        test_transpose
test_diamond_graph           test_chain_rule_through_layers
test_chain_with_softmax      test_log_softmax_picked_element
```

`tests/test_nn.py` covers module sanity:

```
test_linear_forward_shape, test_linear_parameters_count,
  test_linear_backward_populates_weight_grad
test_layernorm_normalizes_to_unit_variance
test_embedding_forward_shape, test_embedding_backward_accumulates_per_index
test_attention_forward_shape_preserved
test_attention_is_causal           ← perturb position t+1, verify position t unchanged
test_cross_entropy_perfect_prediction, test_cross_entropy_uniform_logits,
  test_cross_entropy_backward_runs
test_sequential_trains_xor         ← XOR with MLP via Adam, full end-to-end
test_sgd_with_momentum_decreases_loss
test_transformer_block_runs        ← full Pre-LN block forward + backward
```

## The copy-task transformer (the real demo)

`examples/copy_task.py` trains a 1-layer Pre-LN transformer
(`d_model=24, n_heads=4, d_ff=48`) to copy a sequence of tokens from
input to output.  Why this task?  It's the simplest workload that
*requires* attention: to emit `x_t`, the model must attend (causally)
to position `t` of the input.

Result on a held-out test sequence:

```
input  = [1, 3, 9, 8, 9, 8]
output = [1, 3, 9, 8, 9, 8]   match = True
```

Convergence (full sequence accuracy hits 100% in ~100 steps,
4 seconds total):

```
step    loss    accuracy
   0   2.50      0%      <- random baseline ~ log(10) = 2.30
 100   0.019   100%      <- already perfect, just polishing now
1499   0.0002  100%
```

That works because:
- `Embedding` correctly scatter-adds gradients to indexed rows
- `MultiHeadAttention` has correct gradients through softmax + matmul + reshape
- `LayerNorm` has correct gradients through the mean/var statistics
- `cross_entropy` is numerically stable (`log_softmax` is its own primitive)
- The Adam optimizer maintains correct first / second moments with bias correction

If *any* of those were wrong, the model wouldn't converge.

## Install + run

```bash
pip install -r requirements.txt

pytest tests/                       # 39 passed in 0.24s
python examples/xor.py              # MLP solves XOR
python examples/copy_task.py        # transformer learns to copy in ~4s
```

## Layout

```
nanograd/
  tensor.py     Tensor + topological sort + broadcasting backward
  ops.py        + - * / ^ neg matmul sum mean exp log relu sigmoid
                tanh softmax log_softmax reshape transpose
  nn.py         Module / Linear / LayerNorm / Embedding /
                MultiHeadAttention / TransformerBlock / Sequential
  optim.py      SGD (+ momentum), Adam (with bias correction)
  losses.py     cross_entropy, mse_loss
tests/
  test_autograd.py  25 grad-check tests vs finite differences
  test_nn.py        14 module / training-loop tests
examples/
  xor.py            MLP solves XOR with Adam in ~100 steps
  copy_task.py      transformer learns sequence copy task in ~4s
```

## Roadmap

- **v0.2.0 -- char-level language model** training on a small text
  corpus (Shakespeare or the nanograd source itself), with sampling
- **v0.2.0 alt -- backward()-free `no_grad()` context** + parameter
  saving/loading
- **v0.3.0 -- conv2d + small CNN on synthetic MNIST**
- **v0.3.0 alt -- mixed-precision (fp32 master + fp16 forward) for
  ~2x speedup**
- **v0.4.0 -- compile() that traces and JITs the graph to bytecode**

## References

- Bishop, *Pattern Recognition and Machine Learning* (2006), Ch. 5 -- chain
  rule + reverse-mode AD as gradient backpropagation
- Goodfellow, Bengio & Courville, *Deep Learning* (2016), Ch. 6.5 -- the
  full algorithmic treatment of backprop
- Vaswani et al., *Attention Is All You Need* (NeurIPS 2017) -- the
  transformer architecture
- Ba, Kiros & Hinton, *Layer Normalization* (arXiv 1607.06450, 2016)
- Kingma & Ba, *Adam: A Method for Stochastic Optimization* (ICLR 2015)
- Andrej Karpathy's [micrograd](https://github.com/karpathy/micrograd)
  is the spiritual inspiration; nanograd extends it with proper NumPy
  arrays, broadcasting, attention, and a working transformer demo.
