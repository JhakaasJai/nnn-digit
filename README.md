# Handwritten Digit Classification from First Principles (NumPy + DigitAI UI)

Implementation of the project specified in `NN_Digit_Classification_Presentation.pptx`:
> *"Design and Implementation of Neural Networks for Handwritten Digit Classification — From first principles using Python & NumPy on the MNIST dataset."*

No deep-learning or machine-learning libraries (no PyTorch, TensorFlow, Keras, or scikit-learn) are used anywhere for training or inference. Every neural network operation is implemented directly in Python and NumPy.

## Project Structure

- `mnist_loader.py` — Downloads and parses the raw MNIST IDX `.gz` binary files (`urllib`, `gzip`, `struct`, `numpy`).
- `neural_network.py` — From-scratch feed-forward neural network (`784 → 128 → 64 → 10`) implementing He initialization, affine layers, ReLU, numerically stable Softmax, categorical cross-entropy loss, manual backpropagation, and mini-batch gradient descent.
- `train.py` — Trains the network on MNIST (50,000 train / 10,000 validation / 10,000 test), saves `model_weights.npz` and `training_history.json`, and generates training/confusion-matrix plots in `plots/`.
- `server.py` — Lightweight HTTP server (`http.server`) connecting the trained NumPy model to the browser UI.
- `ui/` — **DigitAI** web interface (`index.html`, `style.css`, `app.js`) supporting live drawing, image uploading, MNIST-style center-of-mass preprocessing, random MNIST test sample inspection, Softmax probability bars, and hidden-layer ReLU activation stats.
- `test_nn.py` — Unit tests including finite-difference numerical gradient verification for backpropagation.

## Setup & Usage

1. Activate or use the virtual environment (`.venv`):
   ```powershell
   .\.venv\Scripts\python.exe -m pip install -r requirements.txt
   ```
2. Run unit & gradient checks:
   ```powershell
   .\.venv\Scripts\python.exe -m unittest test_nn.py -v
   ```
3. Train the neural network on MNIST:
   ```powershell
   .\.venv\Scripts\python.exe train.py
   ```
4. Start the connected **DigitAI** testing UI:
   ```powershell
   .\.venv\Scripts\python.exe server.py
   ```
   Then open `http://127.0.0.1:8000` in your browser.
