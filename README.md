# Mini Autograd Engine

A lightweight, scalar-value autograd engine and neural network library implemented from scratch in Python.

This project implements a backpropagation engine similar to PyTorch but on a much smaller scale. It builds a dynamically constructed Directed Acyclic Graph (DAG) of operations to calculate gradients automatically. It is designed for educational purposes to understand the fundamentals of deep learning, the chain rule, and how neural networks learn.

## Project Structure

To run the code successfully, organize your files as follows:

```text
project_root/
│
├── core/
│   ├── __init__.py
│   ├── engine.py    # Contains the Value class
│   └── nn.py        # Contains Module, Neuron, Layer, and MLP classes
│
└── main.py          # Contains sanity checks and training loop
```

## Features

* **Scalar Autograd:** Automatic differentiation for scalar values.
* **Computational Graph:** Tracks operations (`+`, `-`, `*`, `/`, `**`) to build a dependency graph.
* **Activation Functions:** Supports `ReLU` and `tanh` non-linearities.
* **PyTorch-like API:** Includes familiar class structures like `Module`, `Layer`, and methods like `zero_grad()` and `backward()`.
* **Optimizer:** Implements basic Stochastic Gradient Descent (SGD).

## Getting Started

### Prerequisites

* Python 3.6+
* No external dependencies (pure Python `math` and `random`).

### Installation

Clone the repository or simply copy the source code into the structure outlined above.

### Usage

You can run the main script to perform a sanity check on the gradients and train a sample Neural Network.

```bash
python main.py

```

## Code Examples

### 1. Basic Autograd (The `Value` Object)

The `Value` object wraps a scalar number and tracks its history to compute gradients.

```python
from core.engine import Value

a = Value(2.0)
b = Value(-3.0)
c = Value(10.0)

# Create a mathematical expression
d = a * b + c  # (2 * -3) + 10 = 4
e = d.relu()   # ReLU(4) = 4

# Backpropagate
e.backward()

print(f"Result: {e.value}")       # 4.0
print(f"Gradient of a: {a.gradient}") # -3.0 (dL/da)

```

### 2. Building a Neural Network

You can easily construct a Multi-Layer Perceptron (MLP) using the `nn` module.

```python
from core.nn import MLP

# Initialize a network
# 3 inputs -> Layer 1 (4 neurons) -> Layer 2 (4 neurons) -> Output (1 neuron)
model = MLP(3, [4, 4, 1])

# Forward pass with dummy data
x = [2.0, 3.0, -1.0]
output = model(x)

print(output)

```

### 3. Training Loop

The `main.py` file contains a full training loop example. Here is the logic in a nutshell:

```python
# 1. Forward Pass
prediction = model(x)

# 2. Calculate Loss (Mean Squared Error)
loss = (prediction - target)**2

# 3. Zero Gradients (flush old history)
model.zero_grad()

# 4. Backward Pass (calculate new gradients)
loss.backward()

# 5. Update Parameters (Gradient Descent)
learning_rate = 0.05
for p in model.parameters():
    p.value += -learning_rate * p.gradient

```

## Mathematical Concept

This engine implements **Reverse-mode Automatic Differentiation**.

1. **Forward Pass:** The code executes normally, calculating values. However, every `Value` object remembers what operation created it and who its children were.
2. **Topological Sort:** When `.backward()` is called, the graph is sorted so that dependencies are processed in the correct order (from output to input).
3. **Chain Rule:** Gradients are calculated by multiplying the local derivative of the operation by the upstream gradient flowing back from the loss function.

## Credits & Inspiration

This project is heavily inspired by **[micrograd](https://github.com/karpathy/micrograd)** by Andrej Karpathy. It serves as a study implementation to demystify how libraries like PyTorch or TensorFlow work under the hood.

## License

This project is open-source and available under the MIT License.