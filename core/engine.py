import math


class Value:
    """ Stores a scalar value, gradient, backward function, children and an operation """

    def __init__(self, value, _children = (), operation = '') -> None:
        self.value = value
        self.gradient = 0.0
        self._backward = lambda: None
        self._children = set(_children)
        self._operation = operation

    def __add__(self, other):
        # Check if other is instance of Value class and get an output
        other = other if isinstance(other, Value) else Value(other)
        output = Value(self.value + other.value, (self, other), "add (+)")

        # Add backward function to output
        def _backward():
            self.gradient += output.gradient
            other.gradient += output.gradient
        output._backward = _backward

        return output

    def __mul__(self, other):
        other = other if isinstance(other, Value) else Value(other)
        output = Value(self.value * other.value, (self, other), 'multiplication (*)')

        def _backward():
            self.gradient += other.value * output.gradient
            other.gradient += self.value * output.gradient
        output._backward = _backward

        return output

    def __pow__(self, other):
        # Only float and int allowed
        assert isinstance(other, (int, float))
        output = Value(self.value ** other, (self,), f'power of {other} (**)')

        def _backward():
            self.gradient += (other * self.value ** (other - 1)) * output.gradient
        output._backward = _backward

        return output

    def relu(self):
        output = Value(0 if self.value < 0 else self.value, (self,), 'ReLU')

        def _backward():
            self.gradient += (output.value > 0) * output.gradient
        output._backward = _backward

        return output

    def tanh(self):
        output = Value(math.tanh(self.value), (self,), 'tanh')

        def _backward():
            self.gradient += (1 - output.value ** 2) * output.gradient
        output._backward = _backward

        return output

    def backward(self):
        topo_list: list[Value] = [] # Topological order of children
        visited = set()

        # Build topological list of children
        def build_topo(value: Value):
            if value not in visited:
                visited.add(value)
                for child in value._children:
                    build_topo(child)
                topo_list.append(value)
        build_topo(self)
        topo_list.reverse()

        # Chain rule
        self.gradient = 1
        for topo_value in topo_list:
            topo_value._backward()

    def __neg__(self):  # -self
        return self * -1

    # Don't need to check if other id instance of Value, because it will be checked in __add__, __pow__ or __mul__
    def __radd__(self, other):  # other + self
        return self + other

    def __sub__(self, other):  # self - other
        return self + (-other)

    def __rsub__(self, other):  # other - self
        return other + (-self)

    def __rmul__(self, other):  # other * self
        return self * other

    def __truediv__(self, other):  # self / other
        return self * other ** -1

    def __rtruediv__(self, other):  # other / self
        return other * self ** -1

    def __repr__(self):
        return f"Value(value={self.value}, gradient={self.gradient})"