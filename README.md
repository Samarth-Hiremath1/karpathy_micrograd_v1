# karpathy_micrograd_v1

A from-scratch reimplementation of [Andrej Karpathy's micrograd](https://github.com/karpathy/micrograd), following his video [*The spelled-out intro to neural networks and backpropagation: building micrograd*](https://www.youtube.com/watch?v=VMj-3S1tku0).

## What this is

`micrograd.py` is a tiny autograd engine and neural network library built around a single class, `Value`, which wraps a scalar and remembers how it was computed. Every arithmetic operation on a `Value` builds a small piece of a computation graph; calling `.backward()` walks that graph in reverse topological order and applies the chain rule at every node, accumulating gradients automatically.

On top of that ~100-line engine sits a minimal neural net library (`Neuron`, `Layer`, `MLP`) that is trained the same way any real framework trains a model: forward pass, compute loss, zero gradients, backward pass, update parameters.

### Structure (commit history doubles as a build log)

1. **`Value` class** — scalar wrapper supporting `+`, `*`, `**`, and friends, with each result tracking its inputs and the op that created it.
2. **Visualization** — `draw_dot()` renders the expression graph with graphviz so you can see the DAG.
3. **Manual backprop** — gradients computed by hand, node by node, applying the chain rule explicitly to build intuition for what autograd has to do.
4. **Automatic backprop** — each op now registers a `_backward` closure; `Value.backward()` topologically sorts the graph and calls every closure in reverse. Adds `tanh`, `exp`, `relu`.
5. **Neural network modules** — `Neuron`, `Layer`, `MLP` composed entirely out of `Value` operations.
6. **Training loop** — trains the MLP on a small toy dataset using plain SGD (`p.data -= lr * p.grad`).
7. **Adam optimizer (personal addition)** — implements Adam from scratch on the same `Value` engine, tracking per-parameter running mean/variance of gradients for adaptive step sizes, and retrains the same model for comparison against vanilla SGD.
8. **This README.**

### Running it

```bash
pip install graphviz
python3 micrograd.py
```

## Personal notes from watching the video

- **The core insight is almost embarrassingly simple**: a neural network is just a big arithmetic expression, and backprop is just the chain rule applied recursively. There's no magic — `d.backward()` is "for every node, multiply my incoming gradient by my local derivative and pass it to my inputs."
- **Closures are the right abstraction for `_backward`.** Each `Value` doesn't need to know about the whole graph — it only needs to know how to push its own gradient to its own immediate children. The topological sort is what stitches the local rules into a correct global gradient computation.
- **Why topological sort matters**: a node's gradient isn't complete until every path that flows into it has been processed. If you call `_backward()` in the wrong order, you'll back-propagate through a node before it has accumulated all of its incoming gradient. Reverse-topo order guarantees each node is "finished" before its own `_backward` runs.
- **`+=` instead of `=` in every `_backward`** is the detail that's easy to miss but breaks everything if you get it wrong — a `Value` can be used multiple times in an expression (e.g., `x + x`), so gradients from every usage need to accumulate, not overwrite.
- **`tanh` as a single fused op vs. building it from `exp`** is a nice illustration of the bias/variance tradeoff in how you design an autograd engine: more primitive ops (like raw `exp`, `+`, `*`) are more composable and "correct" in spirit, but a fused op like `tanh` is more efficient and numerically nicer — real frameworks (PyTorch, etc.) make this exact tradeoff constantly.
- **Tying it to real frameworks**: once `Value.backward()` works, the leap to "this is what `loss.backward()` does in PyTorch" stops being a black box. The `Neuron`/`Layer`/`MLP` classes map directly onto `nn.Linear` and friends — it's the same idea with way more engineering around it (batching, GPU kernels, mixed precision).
- **Adding Adam was the most clarifying extension for me.** Implementing vanilla SGD (`p.data -= lr * p.grad`) makes you appreciate why it's unstable — every parameter gets the exact same step size regardless of how noisy or large its gradient has historically been. Writing Adam from scratch on top of micrograd's own `Value` objects (no new abstractions, just `m`, `v`, and a step counter `t`) made the connection between "the autograd engine" and "the optimizer" much more concrete — the optimizer never touches the graph at all, it only ever reads `.grad` and writes `.data`.
- **Biggest takeaway**: understanding micrograd end-to-end demystifies the rest of deep learning more than any amount of reading PyTorch docs. Everything else — attention, convolutions, transformers — is the same `Value.backward()` idea, just with tensors instead of scalars and a lot more engineering for speed.
