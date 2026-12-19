"""Stateful training session backend for step-by-step neural network visualization.

Uses only NumPy and our from-scratch NeuralNetwork + MNIST loader so every
forward pass, backward pass, weight update, and metric is authentic.
"""

from typing import Any
import numpy as np

from mnist_loader import load_mnist
from neural_network import NeuralNetwork, cross_entropy_loss


# Fixed representative neuron indices shown in the node-link topology diagram
# so the graph stays crisp and readable while representing 784 -> H1 -> H2 -> 10.
INPUT_SAMPLE_COUNT = 14
HIDDEN_SAMPLE_COUNT = 14


def _representative_indices(total: int, count: int) -> list[int]:
    if total <= count:
        return list(range(total))
    return [int(v) for v in np.linspace(0, total - 1, count, dtype=int)]


class TrainingSession:
    """Manages an interactive, step-by-step training run on MNIST."""

    def __init__(self, data_dir: str = "data") -> None:
        (x_train, y_train), (x_val, y_val), _ = load_mnist(data_dir=data_dir, val_size=10000, seed=42)
        self.x_train = x_train
        self.y_train = y_train
        self.x_val = x_val
        self.y_val = y_val

        # Fixed 1,000-image validation slice for responsive live val curves during stepping.
        self.x_val_fast = x_val[:1000]
        self.y_val_fast = y_val[:1000]

        self.net: NeuralNetwork
        self.hidden_layers: tuple[int, int] = (128, 64)
        self.learning_rate: float = 0.1
        self.batch_size: int = 32
        self.seed: int = 42
        self.rng = np.random.default_rng(self.seed)

        self.step_count: int = 0
        self.epoch: int = 0
        self.cursor: int = 0
        self.perm: np.ndarray = np.arange(len(self.x_train))

        self.phase: str = "initial"  # "initial" | "forwarded" | "updated"
        self.pending_cache: dict[str, Any] | None = None
        self.last_batch: tuple[np.ndarray, np.ndarray] | None = None
        self.last_forward: dict[str, Any] | None = None
        self.last_backward: dict[str, Any] | None = None
        self.last_grad_norms: list[float] = [0.0, 0.0, 0.0]
        self.last_delta_norms: list[float] = [0.0, 0.0, 0.0]

        self.history: dict[str, list[float | int]] = {}
        self.reset()

    def reset(
        self,
        hidden_layers: tuple[int, int] | list[int] = (128, 64),
        learning_rate: float = 0.1,
        batch_size: int = 32,
        seed: int = 42,
    ) -> dict[str, Any]:
        """Re-initialize weights before training and reset all step/curve history."""
        self.hidden_layers = (int(hidden_layers[0]), int(hidden_layers[1]))
        self.learning_rate = float(learning_rate)
        self.batch_size = max(1, int(batch_size))
        self.seed = int(seed)
        self.rng = np.random.default_rng(self.seed)

        self.net = NeuralNetwork(layer_sizes=(784, *self.hidden_layers, 10), seed=self.seed)
        self.step_count = 0
        self.epoch = 0
        self.cursor = 0
        self.perm = self.rng.permutation(len(self.x_train))

        self.phase = "initial"
        self.pending_cache = None
        self.last_batch = None
        self.last_forward = None
        self.last_backward = None
        self.last_grad_norms = [0.0] * len(self.net.weights)
        self.last_delta_norms = [0.0] * len(self.net.weights)

        val_loss, val_acc = self.net.evaluate(self.x_val_fast, self.y_val_fast)
        self.history = {
            "steps": [0],
            "train_loss": [round(val_loss, 4)],
            "train_acc": [round(val_acc, 4)],
            "val_steps": [0],
            "val_loss": [round(val_loss, 4)],
            "val_acc": [round(val_acc, 4)],
        }
        return self.snapshot()

    def _next_batch(self) -> tuple[np.ndarray, np.ndarray]:
        if self.cursor + self.batch_size > len(self.x_train):
            self.epoch += 1
            self.cursor = 0
            self.perm = self.rng.permutation(len(self.x_train))

        idx = self.perm[self.cursor : self.cursor + self.batch_size]
        self.cursor += self.batch_size
        return self.x_train[idx], self.y_train[idx]

    def forward_step(self, reuse_sample: bool = False) -> dict[str, Any]:
        """Run forward propagation on the next (or pinned) batch without updating weights."""
        if reuse_sample and self.pending_cache is not None:
            x_batch = self.pending_cache["x_batch"]
            y_batch = self.pending_cache["y_batch"]
        elif reuse_sample and self.last_batch is not None:
            x_batch, y_batch = self.last_batch
        else:
            x_batch, y_batch = self._next_batch()

        probs, pre_act, activations = self.net.forward(x_batch)
        batch_loss = cross_entropy_loss(probs, y_batch)
        batch_preds = np.argmax(probs, axis=1)
        batch_acc = float(np.mean(batch_preds == y_batch))

        sample_probs = probs[0]
        sample_label = int(y_batch[0])
        sample_pred = int(batch_preds[0])
        sample_loss = cross_entropy_loss(sample_probs.reshape(1, 10), np.array([sample_label]))

        self.last_batch = (x_batch, y_batch)
        self.pending_cache = {
            "x_batch": x_batch,
            "y_batch": y_batch,
            "probs": probs,
            "pre_act": pre_act,
            "activations": activations,
            "batch_loss": batch_loss,
            "batch_acc": batch_acc,
            "sample_loss": sample_loss,
        }
        self.last_forward = {
            "sample_pixels": x_batch[0].tolist(),
            "true_label": sample_label,
            "predicted_digit": sample_pred,
            "confidence": float(sample_probs[sample_pred]),
            "probabilities": [float(p) for p in sample_probs],
            "sample_loss": round(sample_loss, 4),
            "batch_loss": round(batch_loss, 4),
            "batch_acc": round(batch_acc, 4),
            "h1_activations": [float(v) for v in activations[1][0]],
            "h2_activations": [float(v) for v in activations[2][0]],
        }
        self.last_backward = None
        self.phase = "forwarded"
        return self.snapshot()

    def backward_step(self, record_val: bool = True, force_val: bool = False) -> dict[str, Any]:
        """Run backpropagation and gradient descent on the cached forward pass."""
        if self.pending_cache is None:
            self.forward_step()

        cache = self.pending_cache
        assert cache is not None

        grad_w, grad_b = self.net.backward(cache["y_batch"], cache["pre_act"], cache["activations"])
        self.net.step(grad_w, grad_b, self.learning_rate)

        self.last_grad_norms = [round(float(np.linalg.norm(gw)), 4) for gw in grad_w]
        self.last_delta_norms = [round(float(np.linalg.norm(gw) * self.learning_rate), 4) for gw in grad_w]

        # Measure immediate improvement on the same sample after the weight correction.
        sample_x = cache["x_batch"][:1]
        sample_y = cache["y_batch"][:1]
        after_probs = self.net.predict_proba(sample_x)[0]
        after_pred = int(np.argmax(after_probs))
        after_loss = cross_entropy_loss(after_probs.reshape(1, 10), sample_y)

        # Output error signal for the first sample: dZ = y_hat - y
        target_vec = np.zeros(10, dtype=np.float32)
        target_vec[int(sample_y[0])] = 1.0
        output_error = (cache["probs"][0] - target_vec).tolist()

        self.last_backward = {
            "loss_before": round(cache["sample_loss"], 4),
            "loss_after": round(after_loss, 4),
            "pred_after": after_pred,
            "confidence_after": round(float(after_probs[after_pred]), 4),
            "output_error": [round(float(v), 4) for v in output_error],
            "grad_norms": self.last_grad_norms,
            "delta_norms": self.last_delta_norms,
        }

        self.step_count += 1
        self.history["steps"].append(self.step_count)
        self.history["train_loss"].append(round(cache["batch_loss"], 4))
        self.history["train_acc"].append(round(cache["batch_acc"], 4))

        if force_val or (record_val and (self.step_count <= 20 or self.step_count % 5 == 0)):
            val_loss, val_acc = self.net.evaluate(self.x_val_fast, self.y_val_fast)
            self.history["val_steps"].append(self.step_count)
            self.history["val_loss"].append(round(val_loss, 4))
            self.history["val_acc"].append(round(val_acc, 4))

        self.pending_cache = None
        self.phase = "updated"
        return self.snapshot()

    def auto_steps(self, count: int = 1) -> dict[str, Any]:
        """Execute `count` complete forward + backward updates in a single call."""
        count = max(1, min(int(count), 100))
        for idx in range(count):
            if self.phase != "forwarded":
                self.forward_step()
            is_last = idx == count - 1
            self.backward_step(record_val=False, force_val=is_last)
        return self.snapshot()

    def inspect_neuron(self, layer_idx: int, neuron_idx: int) -> dict[str, Any]:
        """Return detailed incoming weights, outgoing weights, and bias for a single neuron."""
        if layer_idx < 1 or layer_idx > len(self.net.weights):
            raise ValueError(f"Invalid layer index {layer_idx}")

        w_mat = self.net.weights[layer_idx - 1]
        b_vec = self.net.biases[layer_idx - 1]
        if neuron_idx < 0 or neuron_idx >= w_mat.shape[1]:
            raise ValueError(f"Invalid neuron index {neuron_idx} for layer {layer_idx}")

        incoming = w_mat[:, neuron_idx]
        outgoing = (
            self.net.weights[layer_idx][neuron_idx, :]
            if layer_idx < len(self.net.weights)
            else np.empty((0,), dtype=np.float32)
        )
        result: dict[str, Any] = {
            "layer_idx": layer_idx,
            "neuron_idx": neuron_idx,
            "bias": round(float(b_vec[0, neuron_idx]), 5),
            "incoming_weights": [round(float(v), 4) for v in incoming],
            "outgoing_weights": [round(float(v), 4) for v in outgoing],
            "weight_min": round(float(np.min(incoming)), 4),
            "weight_max": round(float(np.max(incoming)), 4),
            "weight_std": round(float(np.std(incoming)), 4),
        }
        if layer_idx == 1 and self.last_forward is not None:
            result["activation"] = round(self.last_forward["h1_activations"][neuron_idx], 4)
        elif layer_idx == 2 and self.last_forward is not None:
            result["activation"] = round(self.last_forward["h2_activations"][neuron_idx], 4)
        elif layer_idx == 3 and self.last_forward is not None:
            result["activation"] = round(self.last_forward["probabilities"][neuron_idx], 4)
        return result

    def weights_3d_payload(self, max_edges_per_layer: int = 450) -> dict[str, Any]:
        """Return full W3 and top-magnitude W1/W2 edges for fast 3D rendering."""
        def top_edges(mat: np.ndarray, limit: int) -> list[list[float | int]]:
            flat = np.abs(mat).ravel()
            k = min(limit, flat.size)
            if k == 0:
                return []
            top_flat_idx = np.argpartition(flat, -k)[-k:]
            rows, cols = np.unravel_index(top_flat_idx, mat.shape)
            return [[int(r), int(c), round(float(mat[r, c]), 4)] for r, c in zip(rows, cols)]

        return {
            "layer_sizes": self.net.layer_sizes,
            "w1_top": top_edges(self.net.weights[0], max_edges_per_layer),
            "w2_top": top_edges(self.net.weights[1], max_edges_per_layer),
            "w3_all": np.round(self.net.weights[2], 4).tolist(),
        }

    def _build_topology_snapshot(self) -> dict[str, Any]:
        """Extract representative nodes and edge weights for clean SVG rendering."""
        in_idx = _representative_indices(784, INPUT_SAMPLE_COUNT)
        h1_idx = _representative_indices(self.hidden_layers[0], HIDDEN_SAMPLE_COUNT)
        h2_idx = _representative_indices(self.hidden_layers[1], HIDDEN_SAMPLE_COUNT)
        out_idx = list(range(10))

        # Edge matrices sliced to representative neurons so frontend renders smoothly.
        e_in_h1 = self.net.weights[0][np.ix_(in_idx, h1_idx)]
        e_h1_h2 = self.net.weights[1][np.ix_(h1_idx, h2_idx)]
        e_h2_out = self.net.weights[2][np.ix_(h2_idx, out_idx)]

        # Default zero activations before the first forward pass.
        if self.last_forward is not None:
            in_act = [round(self.last_forward["sample_pixels"][i], 3) for i in in_idx]
            h1_act = [round(self.last_forward["h1_activations"][i], 3) for i in h1_idx]
            h2_act = [round(self.last_forward["h2_activations"][i], 3) for i in h2_idx]
            out_act = [round(v, 4) for v in self.last_forward["probabilities"]]
        else:
            in_act = [0.0] * len(in_idx)
            h1_act = [0.0] * len(h1_idx)
            h2_act = [0.0] * len(h2_idx)
            out_act = [0.0] * 10

        return {
            "layer_sizes": self.net.layer_sizes,
            "node_indices": {
                "input": in_idx,
                "h1": h1_idx,
                "h2": h2_idx,
                "output": out_idx,
            },
            "node_activations": {
                "input": in_act,
                "h1": h1_act,
                "h2": h2_act,
                "output": out_act,
            },
            "edges": {
                "w1": np.round(e_in_h1, 3).tolist(),
                "w2": np.round(e_h1_h2, 3).tolist(),
                "w3": np.round(e_h2_out, 3).tolist(),
            },
        }

    def _weight_stats(self) -> list[dict[str, Any]]:
        stats = []
        names = ["W1 (Input → Hidden 1)", "W2 (Hidden 1 → Hidden 2)", "W3 (Hidden 2 → Output)"]
        for idx, w in enumerate(self.net.weights):
            stats.append(
                {
                    "name": names[idx],
                    "shape": list(w.shape),
                    "mean": round(float(np.mean(w)), 5),
                    "std": round(float(np.std(w)), 5),
                    "min": round(float(np.min(w)), 4),
                    "max": round(float(np.max(w)), 4),
                    "grad_norm": self.last_grad_norms[idx],
                    "delta_norm": self.last_delta_norms[idx],
                }
            )
        return stats

    def snapshot(self) -> dict[str, Any]:
        """Serialize the complete visual state for the training UI."""
        # If before first forward pass, preview the very first training digit so user sees input.
        if self.last_forward is None:
            idx = int(self.perm[self.cursor])
            preview_sample = {
                "sample_pixels": self.x_train[idx].tolist(),
                "true_label": int(self.y_train[idx]),
                "predicted_digit": None,
                "confidence": 0.0,
                "probabilities": [0.0] * 10,
                "sample_loss": None,
                "batch_loss": None,
                "batch_acc": None,
                "h1_activations": [0.0] * self.hidden_layers[0],
                "h2_activations": [0.0] * self.hidden_layers[1],
            }
        else:
            preview_sample = self.last_forward

        return {
            "phase": self.phase,
            "step": self.step_count,
            "epoch": self.epoch,
            "epoch_progress": round(self.cursor / len(self.x_train), 4),
            "learning_rate": self.learning_rate,
            "batch_size": self.batch_size,
            "hidden_layers": list(self.hidden_layers),
            "sample": preview_sample,
            "backward": self.last_backward,
            "topology": self._build_topology_snapshot(),
            "weight_stats": self._weight_stats(),
            "history": self.history,
        }
