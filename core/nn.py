import random

from core.engine import Value

class Module:
    def zero_grad(self):
        for p in self.parameters():
            p.gradient = 0.0

    def parameters(self) -> list[Value]:
        return []


class Neuron(Module):
    def __init__(self, number_of_inputs, activation_function = "tanh") -> None:
        self.weights = [Value(random.uniform(-1,1)) for _ in range(number_of_inputs)]
        self.bias = Value(0)
        self.activation_function = activation_function

    def __call__(self, inputs) -> Value:
        activation = sum((weight_i * input_i for weight_i, input_i in zip(self.weights, inputs)), self.bias)
        if self.activation_function == "tanh":
            return activation.tanh()
        else:
            return activation.relu()

    def parameters(self) -> list[Value]:
        return self.weights + [self.bias]

    def __repr__(self) -> str:
        return f"{'ReLU' if self.activation_function == 'relu' else 'tanh'}Neuron({len(self.weights)})"


class Layer(Module):
    def __init__(self, number_of_inputs, number_of_outputs, activation_function = "tanh") -> None:
        self.neurons = [Neuron(number_of_inputs, activation_function) for _ in range(number_of_outputs)]

    def __call__(self, inputs) -> Value:
        out = [neuron(inputs) for neuron in self.neurons]
        return out[0] if len(out) == 1 else out

    def parameters(self) -> list[Value]:
        return [parameter for neuron in self.neurons for parameter in neuron.parameters()]

    def __repr__(self) -> str:
        return f"Layer of [{', '.join(str(neuron) for neuron in self.neurons)}]"


class MLP(Module):
    def __init__(self, number_of_inputs, number_of_outputs, activation_function = "tanh") -> None:
        size_of_matrix = [number_of_inputs] + number_of_outputs
        self.layers = [
            Layer(size_of_matrix[i], size_of_matrix[i+1], activation_function) for i in range(len(number_of_outputs))
        ]

    def __call__(self, inputs) -> list[Value]:
        outputs = []
        for layer in self.layers:
            outputs = layer(inputs)
        return outputs

    def parameters(self) -> list[Value]:
        return [parameter for layer in self.layers for parameter in layer.parameters()]

    def __repr__(self) -> str:
        return f"MLP of [{', '.join(str(layer) for layer in self.layers)}]"