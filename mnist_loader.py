"""Download and parse the MNIST handwritten digit dataset from raw IDX files.

Uses only Python's standard library (urllib, gzip, struct) and NumPy so no
deep-learning or dataset-wrapper libraries are required.
"""

from pathlib import Path
import gzip
import struct
import urllib.request

import numpy as np

MNIST_MIRRORS = (
    "https://storage.googleapis.com/cvdf-datasets/mnist/",
    "https://ossci-datasets.s3.amazonaws.com/mnist/",
)

MNIST_FILES = {
    "train_images": "train-images-idx3-ubyte.gz",
    "train_labels": "train-labels-idx1-ubyte.gz",
    "test_images": "t10k-images-idx3-ubyte.gz",
    "test_labels": "t10k-labels-idx1-ubyte.gz",
}


def download_file(filename: str, data_dir: Path) -> Path:
    """Download a single MNIST .gz file into data_dir if it is not already cached."""
    data_dir.mkdir(parents=True, exist_ok=True)
    target = data_dir / filename
    if target.exists():
        return target

    last_error: Exception | None = None
    for base_url in MNIST_MIRRORS:
        url = base_url + filename
        try:
            print(f"Downloading {filename} from {base_url}...")
            urllib.request.urlretrieve(url, target)
            return target
        except Exception as exc:  # noqa: BLE001 - try next mirror
            last_error = exc
            if target.exists():
                target.unlink()

    raise RuntimeError(f"Failed to download {filename}: {last_error}")


def parse_idx_images(filepath: Path) -> np.ndarray:
    """Parse an IDX3 gzipped image file into float32 array of shape (N, 784) in [0, 1]."""
    with gzip.open(filepath, "rb") as f:
        magic, count, rows, cols = struct.unpack(">IIII", f.read(16))
        if magic != 2051:
            raise ValueError(f"Invalid image IDX magic number {magic} in {filepath}")
        raw = np.frombuffer(f.read(), dtype=np.uint8)

    images = raw.reshape(count, rows * cols).astype(np.float32) / 255.0
    return images


def parse_idx_labels(filepath: Path) -> np.ndarray:
    """Parse an IDX1 gzipped label file into uint8 array of shape (N,)."""
    with gzip.open(filepath, "rb") as f:
        magic, count = struct.unpack(">II", f.read(8))
        if magic != 2049:
            raise ValueError(f"Invalid label IDX magic number {magic} in {filepath}")
        labels = np.frombuffer(f.read(), dtype=np.uint8)

    if len(labels) != count:
        raise ValueError(f"Expected {count} labels, got {len(labels)}")
    return labels


def load_mnist(
    data_dir: str | Path = "data",
    val_size: int = 10000,
    seed: int = 42,
) -> tuple[tuple[np.ndarray, np.ndarray], tuple[np.ndarray, np.ndarray], tuple[np.ndarray, np.ndarray]]:
    """Load MNIST as (train, val, test) tuples of (images, labels).

    Images have shape (N, 784) with values in [0.0, 1.0].
    Labels are integer class indices 0..9 with shape (N,).
    """
    cache_dir = Path(data_dir)
    paths = {key: download_file(fname, cache_dir) for key, fname in MNIST_FILES.items()}

    all_train_images = parse_idx_images(paths["train_images"])
    all_train_labels = parse_idx_labels(paths["train_labels"])
    test_images = parse_idx_images(paths["test_images"])
    test_labels = parse_idx_labels(paths["test_labels"])

    if val_size <= 0:
        empty_x = np.empty((0, 784), dtype=np.float32)
        empty_y = np.empty((0,), dtype=np.uint8)
        return (all_train_images, all_train_labels), (empty_x, empty_y), (test_images, test_labels)

    rng = np.random.default_rng(seed)
    indices = rng.permutation(len(all_train_images))
    val_idx, train_idx = indices[:val_size], indices[val_size:]

    x_train, y_train = all_train_images[train_idx], all_train_labels[train_idx]
    x_val, y_val = all_train_images[val_idx], all_train_labels[val_idx]
    return (x_train, y_train), (x_val, y_val), (test_images, test_labels)
