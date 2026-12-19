"""Feed-forward neural network implemented from first principles using only NumPy.

Every core operation — He weight initialization, affine forward pass, ReLU and
Softmax activations, cross-entropy loss, manual chain-rule backpropagation, and
gradient descent parameter updates — is written explicitly without any ML libraries.
"""

from pathlib import Path
import numpy as np


def relu(z: np.ndarray) -> np.ndarray:
    """Apply Rectified Linear Unit activation element-wise: max(0, z)."""
    return np.maximum(0.0, z)


def relu_derivative(z: np.ndarray) -> np.ndarray:
    """Derivative of ReLU with respect to pre-activation z."""
    return (z > 0.0).astype(z.dtype)


def softmax(z: np.ndarray) -> np.ndarray:
    """Numerically stable row-wise Softmax converting logits to class probabilities."""
    shifted = z - np.max(z, axis=1, keepdims=True)
    exp_scores = np.exp(shifted)
    return exp_scores / np.sum(exp_scores, axis=1, keepdims=True)


def one_hot(labels: np.ndarray, num_classes: int = 10) -> np.ndarray:
    """Convert integer class labels (N,) into a one-hot matrix (N, num_classes)."""
    encoded = np.zeros((len(labels), num_classes), dtype=np.float32)
    encoded[np.arange(len(labels)), labels] = 1.0
    return encoded


def cross_entropy_loss(probs: np.ndarray, labels: np.ndarray) -> float:
    """Compute mean categorical cross-entropy loss from predicted probabilities."""
    clipped = np.clip(probs, 1e-12, 1.0 - 1e-12)
    batch_size = len(labels)
    correct_log_probs = -np.log(clipped[np.arange(batch_size), labels])
    return float(np.mean(correct_log_probs))


class NeuralNetwork:
    """Multi-layer perceptron for digit classification built strictly with NumPy."""

    def __init__(self, layer_sizes: list[int] | tuple[int, ...] = (784, 128, 64, 10), seed: int = 42) -> None:
        """Initialize weights with He normal scaling and biases with zeros."""
        if len(layer_sizes) < 2:
            raise ValueError("Network requires at least an input and output layer.")

        self.layer_sizes = list(layer_sizes)
        self.weights: list[np.ndarray] = []
        self.biases: list[np.ndarray] = []

        rng = np.random.default_rng(seed)
        for n_in, n_out in zip(self.layer_sizes[:-1], self.layer_sizes[1:]):
            # He initialization preserves activation variance through ReLU layers.
            scale = np.sqrt(2.0 / n_in)
            w = rng.normal(0.0, scale, size=(n_in, n_out)).astype(np.float32)
            b = np.zeros((1, n_out), dtype=np.float32)
            self.weights.append(w)
            self.biases.append(b)

    def forward(self, x: np.ndarray) -> tuple[np.ndarray, list[np.ndarray], list[np.ndarray]]:
        """Run forward propagation and return (probabilities, pre_activations, activations)."""
        activations = [x]
        pre_activations: list[np.ndarray] = []
        current = x

        num_layers = len(self.weights)
        for idx in range(num_layers):
            z = current @ self.weights[idx] + self.biases[idx]
            pre_activations.append(z)
            if idx < num_layers - 1:
                current = relu(z)
            else:
                current = softmax(z)
            activations.append(current)

        return current, pre_activations, activations

    def backward(
        self,
        labels: np.ndarray,
        pre_activations: list[np.ndarray],
        activations: list[np.ndarray],
    ) -> tuple[list[np.ndarray], list[np.ndarray]]:
        """Compute gradients (dW, db) for all layers via explicit backpropagation."""
        num_layers = len(self.weights)
        grad_w = [np.empty_like(w) for w in self.weights]
        grad_b = [np.empty_like(b) for b in self.biases]

        batch_size = len(labels)
        probs = activations[-1]
        targets = one_hot(labels, num_classes=self.layer_sizes[-1])

        # Combined derivative of Softmax + Cross-Entropy with respect to output logits Z.
        dz = (probs - targets) / batch_size

        for idx in reversed(range(num_layers)):
            prev_a = activations[idx]
            grad_w[idx] = prev_a.T @ dz
            grad_b[idx] = np.sum(dz, axis=0, keepdims=True)

            if idx > 0:
                da_prev = dz @ self.weights[idx].T
                dz = da_prev * relu_derivative(pre_activations[idx - 1])

        return grad_w, grad_b

    def step(self, grad_w: list[np.ndarray], grad_b: list[np.ndarray], learning_rate: float) -> None:
        """Update every weight matrix and bias vector using gradient descent."""
        for idx in range(len(self.weights)):
            self.weights[idx] -= learning_rate * grad_w[idx]
            self.biases[idx] -= learning_rate * grad_b[idx]

    def train_batch(self, x_batch: np.ndarray, y_batch: np.ndarray, learning_rate: float) -> float:
        """Perform one forward + backward + update cycle on a mini-batch and return loss."""
        probs, pre_activations, activations = self.forward(x_batch)
        loss = cross_entropy_loss(probs, y_batch)
        grad_w, grad_b = self.backward(y_batch, pre_activations, activations)
        self.step(grad_w, grad_b, learning_rate)
        return loss

    def predict_proba(self, x: np.ndarray) -> np.ndarray:
        """Return class probability distribution of shape (N, 10) for input x."""
        probs, _, _ = self.forward(x)
        return probs

    def predict(self, x: np.ndarray) -> np.ndarray:
        """Return predicted digit class (0..9) for each row in x."""
        return np.argmax(self.predict_proba(x), axis=1)

    def evaluate(self, x: np.ndarray, y: np.ndarray) -> tuple[float, float]:
        """Return (loss, accuracy) on dataset (x, y)."""
        probs = self.predict_proba(x)
        loss = cross_entropy_loss(probs, y)
        preds = np.argmax(probs, axis=1)
        accuracy = float(np.mean(preds == y))
        return loss, accuracy

    def save(self, filepath: str | Path) -> None:
        """Save network architecture and learned weights/biases to a .npz archive."""
        payload: dict[str, np.ndarray] = {
            "layer_sizes": np.array(self.layer_sizes, dtype=np.int32),
        }
        for idx, (w, b) in enumerate(zip(self.weights, self.biases)):
            payload[f"W{idx}"] = w
            payload[f"b{idx}"] = b
        np.savez(filepath, **payload)

    @classmethod
    def load(cls, filepath: str | Path) -> "NeuralNetwork":
        """Load a previously saved NeuralNetwork from a .npz archive."""
        data = np.load(filepath)
        layer_sizes = [int(v) for v in data["layer_sizes"]]
        net = cls(layer_sizes=layer_sizes)
        for idx in range(len(net.weights)):
            net.weights[idx] = data[f"W{idx}"].astype(np.float32)
            net.biases[idx] = data[f"b{idx}"].astype(np.float32)
        return net
