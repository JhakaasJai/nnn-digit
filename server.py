"""Lightweight HTTP server connecting the DigitAI web UI to the NumPy neural network."""

from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse
import json
import mimetypes
import random
import sys

import numpy as np

from mnist_loader import MNIST_FILES, parse_idx_images, parse_idx_labels
from neural_network import NeuralNetwork
from training_session import TrainingSession

ROOT_DIR = Path(__file__).resolve().parent
UI_DIR = ROOT_DIR / "ui"
PLOTS_DIR = ROOT_DIR / "plots"
WEIGHTS_PATH = ROOT_DIR / "model_weights.npz"
HISTORY_PATH = ROOT_DIR / "training_history.json"
DATA_DIR = ROOT_DIR / "data"


class AppState:
    """Holds the loaded NumPy model, training summary, and optional MNIST test samples."""

    def __init__(self) -> None:
        if not WEIGHTS_PATH.exists():
            raise FileNotFoundError(
                f"Model weights not found at {WEIGHTS_PATH}. Run 'python train.py' first."
            )
        self.net = NeuralNetwork.load(WEIGHTS_PATH)
        self.history = self._load_history()
        self.test_images, self.test_labels = self._load_test_samples()
        self.training = TrainingSession(data_dir=str(DATA_DIR))

    @staticmethod
    def _load_history() -> dict:
        if HISTORY_PATH.exists():
            with open(HISTORY_PATH, "r", encoding="utf-8") as f:
                return json.load(f)
        return {}

    @staticmethod
    def _load_test_samples() -> tuple[np.ndarray | None, np.ndarray | None]:
        img_path = DATA_DIR / MNIST_FILES["test_images"]
        lbl_path = DATA_DIR / MNIST_FILES["test_labels"]
        if img_path.exists() and lbl_path.exists():
            return parse_idx_images(img_path), parse_idx_labels(lbl_path)
        return None, None

    def predict_vector(self, pixels: list[float]) -> dict:
        """Run a forward pass on a 784-element pixel vector and format response JSON."""
        vec = np.array(pixels, dtype=np.float32)
        if vec.shape != (784,):
            raise ValueError(f"Expected 784 pixel values, got shape {vec.shape}.")
        vec = np.clip(vec, 0.0, 1.0).reshape(1, 784)

        probs, _, activations = self.net.forward(vec)
        prob_list = [float(p) for p in probs[0]]
        predicted = int(np.argmax(probs[0]))
        confidence = float(probs[0, predicted])

        hidden_stats = []
        for layer_idx, act in enumerate(activations[1:-1], start=1):
            active_count = int(np.sum(act > 0))
            hidden_stats.append(
                {
                    "layer": f"Hidden {layer_idx}",
                    "units": int(act.shape[1]),
                    "active_units": active_count,
                    "mean_activation": round(float(np.mean(act)), 4),
                }
            )

        return {
            "predicted_digit": predicted,
            "confidence": confidence,
            "probabilities": prob_list,
            "hidden_layers": hidden_stats,
        }


def make_handler(state: AppState):
    """Create a request handler class bound to shared AppState."""

    class DigitRequestHandler(BaseHTTPRequestHandler):
        def _send_json(self, payload: dict, status: int = 200) -> None:
            body = json.dumps(payload).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _send_file(self, base_dir: Path, rel_path: str) -> None:
            target = (base_dir / rel_path).resolve()
            if not str(target).startswith(str(base_dir.resolve())) or not target.is_file():
                self.send_error(404, "File not found")
                return

            content_type, _ = mimetypes.guess_type(str(target))
            data = target.read_bytes()
            self.send_response(200)
            self.send_header("Content-Type", content_type or "application/octet-stream")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def _read_json_body(self) -> dict:
            length = int(self.headers.get("Content-Length", "0"))
            if length <= 0:
                return {}
            raw_body = self.rfile.read(length)
            return json.loads(raw_body.decode("utf-8"))

        def do_GET(self) -> None:
            parsed = urlparse(self.path)
            path = parsed.path
            if path == "/":
                self._send_file(UI_DIR, "index.html")
            elif path == "/train":
                self._send_file(UI_DIR, "train.html")
            elif path == "/api/metrics":
                self._send_json(state.history)
            elif path == "/api/sample":
                if state.test_images is None or state.test_labels is None:
                    self._send_json({"error": "MNIST test dataset not cached in data/"}, status=404)
                    return
                idx = random.randrange(len(state.test_images))
                pixels = state.test_images[idx].tolist()
                result = state.predict_vector(pixels)
                result["pixels"] = pixels
                result["true_label"] = int(state.test_labels[idx])
                result["sample_index"] = idx
                self._send_json(result)
            elif path == "/api/train/state":
                self._send_json(state.training.snapshot())
            elif path == "/api/train/weights3d":
                self._send_json(state.training.weights_3d_payload())
            elif path == "/api/train/neuron":
                query = parse_qs(parsed.query)
                try:
                    layer_idx = int(query.get("layer", ["1"])[0])
                    neuron_idx = int(query.get("index", ["0"])[0])
                    self._send_json(state.training.inspect_neuron(layer_idx, neuron_idx))
                except (ValueError, TypeError) as exc:
                    self._send_json({"error": str(exc)}, status=400)
            elif path.startswith("/plots/"):
                self._send_file(PLOTS_DIR, path.removeprefix("/plots/"))
            else:
                self._send_file(UI_DIR, path.lstrip("/"))

        def do_POST(self) -> None:
            path = urlparse(self.path).path
            try:
                data = self._read_json_body()
            except (json.JSONDecodeError, UnicodeDecodeError) as exc:
                self._send_json({"error": str(exc)}, status=400)
                return

            try:
                if path == "/api/predict":
                    self._send_json(state.predict_vector(data.get("pixels", [])))
                elif path == "/api/train/reset":
                    snap = state.training.reset(
                        hidden_layers=data.get("hidden_layers", [128, 64]),
                        learning_rate=data.get("learning_rate", 0.1),
                        batch_size=data.get("batch_size", 32),
                        seed=data.get("seed", 42),
                    )
                    self._send_json(snap)
                elif path == "/api/train/forward":
                    snap = state.training.forward_step(reuse_sample=bool(data.get("reuse_sample", False)))
                    self._send_json(snap)
                elif path == "/api/train/backward":
                    snap = state.training.backward_step()
                    self._send_json(snap)
                elif path == "/api/train/auto":
                    snap = state.training.auto_steps(count=int(data.get("count", 1)))
                    self._send_json(snap)
                elif path == "/api/train/export":
                    state.training.net.save(WEIGHTS_PATH)
                    state.net = NeuralNetwork.load(WEIGHTS_PATH)
                    self._send_json({"status": "saved", "step": state.training.step_count})
                else:
                    self.send_error(404, "Endpoint not found")
            except (ValueError, TypeError) as exc:
                self._send_json({"error": str(exc)}, status=400)

        def log_message(self, format: str, *args) -> None:  # noqa: A002
            print(f"[Server] {self.address_string()} - {format % args}")

    return DigitRequestHandler


def main() -> None:
    port = int(sys.argv[1]) if len(sys.argv) > 1 else 8000
    state = AppState()
    server = ThreadingHTTPServer(("127.0.0.1", port), make_handler(state))
    print(f"DigitAI server running at http://127.0.0.1:{port}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down DigitAI server.")
        server.server_close()


if __name__ == "__main__":
    main()
