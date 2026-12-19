"""Unit tests verifying forward pass, loss, and analytical backpropagation gradients."""

import tempfile
import unittest
from pathlib import Path

import numpy as np

from neural_network import NeuralNetwork, cross_entropy_loss, relu, softmax


class TestNeuralNetwork(unittest.TestCase):
    """Verify mathematical correctness of the from-scratch NumPy neural network."""

    def test_softmax_probabilities_sum_to_one(self) -> None:
        logits = np.array([[1000.0, 1001.0, 999.0], [-5.0, 0.0, 5.0]], dtype=np.float32)
        probs = softmax(logits)
        np.testing.assert_allclose(np.sum(probs, axis=1), np.ones(2), atol=1e-6)
        self.assertTrue(np.all(probs >= 0.0))

    def test_relu_behavior(self) -> None:
        x = np.array([[-2.0, 0.0, 3.5]], dtype=np.float32)
        np.testing.assert_allclose(relu(x), np.array([[0.0, 0.0, 3.5]], dtype=np.float32))

    def test_numerical_gradient_check(self) -> None:
        """Compare analytical backprop gradients against central finite differences."""
        rng = np.random.default_rng(7)
        net = NeuralNetwork(layer_sizes=(6, 5, 4), seed=7)
        # Use float64 temporarily for tight finite-difference accuracy.
        net.weights = [w.astype(np.float64) for w in net.weights]
        net.biases = [b.astype(np.float64) for b in net.biases]

        x = rng.normal(size=(4, 6))
        y = np.array([0, 2, 1, 3], dtype=np.int64)

        probs, pre_act, act = net.forward(x)
        grad_w, grad_b = net.backward(y, pre_act, act)

        eps = 1e-6
        for layer_idx in range(len(net.weights)):
            w = net.weights[layer_idx]
            for r in range(w.shape[0]):
                for c in range(w.shape[1]):
                    orig = w[r, c]
                    w[r, c] = orig + eps
                    loss_plus = cross_entropy_loss(net.predict_proba(x), y)
                    w[r, c] = orig - eps
                    loss_minus = cross_entropy_loss(net.predict_proba(x), y)
                    w[r, c] = orig
                    num_grad = (loss_plus - loss_minus) / (2 * eps)
                    self.assertAlmostEqual(num_grad, float(grad_w[layer_idx][r, c]), places=5)

            b = net.biases[layer_idx]
            for c in range(b.shape[1]):
                orig = b[0, c]
                b[0, c] = orig + eps
                loss_plus = cross_entropy_loss(net.predict_proba(x), y)
                b[0, c] = orig - eps
                loss_minus = cross_entropy_loss(net.predict_proba(x), y)
                b[0, c] = orig
                num_grad = (loss_plus - loss_minus) / (2 * eps)
                self.assertAlmostEqual(num_grad, float(grad_b[layer_idx][0, c]), places=5)

    def test_save_and_load_roundtrip(self) -> None:
        net = NeuralNetwork(layer_sizes=(8, 6, 10), seed=12)
        x = np.random.default_rng(1).normal(size=(3, 8)).astype(np.float32)
        expected = net.predict_proba(x)

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "weights.npz"
            net.save(path)
            loaded = NeuralNetwork.load(path)
            actual = loaded.predict_proba(x)

        np.testing.assert_allclose(expected, actual, atol=1e-6)


if __name__ == "__main__":
    unittest.main()
