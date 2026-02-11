from core.engine import Value
from core.nn import MLP


def sanity_check():
    """
    Performs a simple sanity check on the Autograd engine.
    Function: f(x, y) = x * y + x
    Analytical Gradients: df/dx = y + 1, df/dy = x
    """
    print("--- Starting Sanity Check ---")

    x = Value(3.0)
    y = Value(4.0)

    # Forward pass: f = 3 * 4 + 3 = 15
    f = x * y + x

    # Backward pass
    f.backward()

    print(f"Expression: f = x * y + x (where x={x.value}, y={y.value})")
    print(f"Forward pass result: {f.value}")

    # Verification
    expected_x_grad = y.value + 1.0
    if x.gradient == expected_x_grad:
        print(f"[OK] x.gradient is {x.gradient}")
    else:
        print(f"[FAIL] x.gradient is {x.gradient}, expected {expected_x_grad}")

    expected_y_grad = x.value
    if y.gradient == expected_y_grad:
        print(f"[OK] y.gradient is {y.gradient}")
    else:
        print(f"[FAIL] y.gradient is {y.gradient}, expected {expected_y_grad}")

    print("--- Sanity Check Complete ---\n")


def train_neural_network():
    """
    Tests the Neural Network modules by training on a simple binary dataset.
    Goal: Reduce Mean Squared Error (MSE) loss.
    """
    print("--- Starting Neural Network Training Test ---")

    # 1. Dataset
    inputs = [
        [2.0, 3.0, -1.0],
        [3.0, -1.0, 0.5],
        [0.5, 1.0, 1.0],
        [1.0, 1.0, -1.0],
    ]
    targets = [1.0, -1.0, -1.0, 1.0]

    # 2. Initialize MLP (3 inputs -> 4 hidden -> 4 hidden -> 1 output)
    model = MLP(3, [4, 4, 1])

    print(f"Model architecture: {model}")

    iterations = 50
    learning_rate = 0.05
    total_loss = Value(0.0)

    for k in range(iterations):

        # --- Forward Pass ---

        # We initialize loss as a Value object explicitly to avoid type errors
        total_loss = Value(0.0)

        for x, ygt in zip(inputs, targets):
            out = model(x)

            # SAFEGUARD: The Layer class returns a list if >1 neuron, or Value if ==1.
            # We must ensure we are working with a single Value object here.
            if isinstance(out, list):
                out = out[0]

            # Accumulate Squared Error
            total_loss += (out - ygt) ** 2

        # --- Backward Pass ---

        # Reset gradients
        model.zero_grad()

        # Backpropagation
        total_loss.backward()

        # --- Update Parameters (SGD) ---
        for p in model.parameters():
            p.value += -learning_rate * p.gradient

        # Logging
        if k % 10 == 0:
            print(f"Step {k}: Loss = {total_loss.value:.4f}")

    # Final validation
    print(f"Final Step {iterations}: Loss = {total_loss.value:.4f}")

    print("Predictions after training:")
    for x, ygt in zip(inputs, targets):
        out = model(x)
        val = out[0] if isinstance(out, list) else out
        print(f"Input: {x} | Target: {ygt} | Prediction: {val.value:.4f}")

    if total_loss.value < 0.1:
        print("[SUCCESS] Model converged.")
    else:
        print("[WARNING] Model didn't converge well.")

    print("--- Training Test Complete ---")


if __name__ == "__main__":
    sanity_check()
    train_neural_network()