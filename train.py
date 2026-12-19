"""Train the from-scratch NumPy neural network on MNIST and save weights + metrics."""

from pathlib import Path
import json
import os
import tempfile
import time

import numpy as np

from mnist_loader import load_mnist
from neural_network import NeuralNetwork


def compute_confusion_matrix(y_true: np.ndarray, y_pred: np.ndarray, num_classes: int = 10) -> np.ndarray:
    """Build a (num_classes, num_classes) confusion matrix using pure NumPy."""
    matrix = np.zeros((num_classes, num_classes), dtype=np.int32)
    np.add.at(matrix, (y_true, y_pred), 1)
    return matrix


def save_plots(history: dict, confusion: np.ndarray, plots_dir: Path) -> None:
    """Render accuracy, loss, and confusion-matrix charts if Matplotlib is installed."""
    os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "matplotlib_cache"))
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        print("Matplotlib not installed; skipping PNG plot export.")
        return

    plots_dir.mkdir(parents=True, exist_ok=True)
    epochs = list(range(len(history["train_acc"])))

    plt.figure(figsize=(7, 4.5))
    plt.plot(epochs, history["train_acc"], "bo-", label="Training Accuracy")
    plt.plot(epochs, history["val_acc"], "x-", color="orange", label="Validation Accuracy")
    plt.title("Model Accuracy")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.grid(True, linestyle="--", alpha=0.5)
    plt.legend()
    plt.tight_layout()
    plt.savefig(plots_dir / "accuracy_curve.png", dpi=150)
    plt.close()

    plt.figure(figsize=(7, 4.5))
    plt.plot(epochs, history["train_loss"], "bo-", label="Training Loss")
    plt.plot(epochs, history["val_loss"], "x-", color="orange", label="Validation Loss")
    plt.title("Model Loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.grid(True, linestyle="--", alpha=0.5)
    plt.legend()
    plt.tight_layout()
    plt.savefig(plots_dir / "loss_curve.png", dpi=150)
    plt.close()

    plt.figure(figsize=(6.5, 5.5))
    plt.imshow(confusion, cmap="Blues")
    plt.title("Test Set Confusion Matrix")
    plt.xlabel("Predicted Digit")
    plt.ylabel("True Digit")
    plt.xticks(range(10))
    plt.yticks(range(10))
    for row in range(10):
        for col in range(10):
            val = int(confusion[row, col])
            color = "white" if val > confusion.max() * 0.5 else "black"
            plt.text(col, row, str(val), ha="center", va="center", color=color, fontsize=8)
    plt.tight_layout()
    plt.savefig(plots_dir / "confusion_matrix.png", dpi=150)
    plt.close()


def train_model(
    epochs: int = 10,
    batch_size: int = 64,
    learning_rate: float = 0.1,
    lr_decay: float = 0.88,
    hidden_layers: tuple[int, ...] = (128, 64),
    seed: int = 42,
    artifacts_dir: str | Path = ".",
) -> dict:
    """Train the NumPy neural network on MNIST and persist weights + evaluation metrics."""
    out_dir = Path(artifacts_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    (x_train, y_train), (x_val, y_val), (x_test, y_test) = load_mnist(data_dir=out_dir / "data", val_size=10000, seed=seed)
    print(f"Dataset loaded -> train: {len(x_train)}, val: {len(x_val)}, test: {len(x_test)}")

    layer_sizes = (784, *hidden_layers, 10)
    net = NeuralNetwork(layer_sizes=layer_sizes, seed=seed)
    rng = np.random.default_rng(seed)

    history: dict[str, list[float]] = {
        "train_loss": [],
        "train_acc": [],
        "val_loss": [],
        "val_acc": [],
    }

    start_time = time.perf_counter()
    num_train = len(x_train)

    for epoch in range(epochs):
        epoch_lr = learning_rate * (lr_decay ** epoch)
        permutation = rng.permutation(num_train)
        x_shuffled = x_train[permutation]
        y_shuffled = y_train[permutation]

        for start in range(0, num_train, batch_size):
            end = start + batch_size
            net.train_batch(x_shuffled[start:end], y_shuffled[start:end], epoch_lr)

        train_loss, train_acc = net.evaluate(x_train, y_train)
        val_loss, val_acc = net.evaluate(x_val, y_val)

        history["train_loss"].append(round(train_loss, 5))
        history["train_acc"].append(round(train_acc, 5))
        history["val_loss"].append(round(val_loss, 5))
        history["val_acc"].append(round(val_acc, 5))

        print(
            f"Epoch {epoch + 1:02d}/{epochs} | "
            f"train_loss={train_loss:.4f} train_acc={train_acc * 100:.2f}% | "
            f"val_loss={val_loss:.4f} val_acc={val_acc * 100:.2f}%"
        )

    elapsed = time.perf_counter() - start_time
    test_loss, test_acc = net.evaluate(x_test, y_test)
    test_preds = net.predict(x_test)
    confusion = compute_confusion_matrix(y_test, test_preds)
    per_digit_acc = [round(float(confusion[d, d] / np.sum(confusion[d])), 4) for d in range(10)]

    print(f"\nTraining complete in {elapsed:.2f}s")
    print(f"Final Test Loss: {test_loss:.4f} | Final Test Accuracy: {test_acc * 100:.2f}%")

    weights_path = out_dir / "model_weights.npz"
    net.save(weights_path)

    summary = {
        "architecture": list(layer_sizes),
        "epochs": epochs,
        "batch_size": batch_size,
        "learning_rate": learning_rate,
        "train_samples": len(x_train),
        "val_samples": len(x_val),
        "test_samples": len(x_test),
        "training_seconds": round(elapsed, 2),
        "test_loss": round(test_loss, 5),
        "test_accuracy": round(test_acc, 5),
        "per_digit_accuracy": per_digit_acc,
        "confusion_matrix": confusion.tolist(),
        "history": history,
    }

    with open(out_dir / "training_history.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    save_plots(history, confusion, out_dir / "plots")
    return summary


if __name__ == "__main__":
    train_model()
