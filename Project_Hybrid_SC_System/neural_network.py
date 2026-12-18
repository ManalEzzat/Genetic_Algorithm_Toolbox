"""
Neural network from scratch (NumPy only) - Training & Model Management part.

Sections
  1. Architecture + forward pass   (minimal version so this file runs alone;
                                    replace with the teammate's architecture part
                                    as long as it keeps the same attribute names)
  2. Backpropagation               (MY PART)
  3. Training loop                 (MY PART)
  4. Evaluation + prediction       (MY PART)
  5. Save / Load                   (MY PART)

Attributes the teammate's code must expose so my part keeps working:
  self.layer_sizes   e.g. [8, 16, 8, 2]
  self.activations   one name per layer (len(layer_sizes)-1), e.g. ["tanh","tanh","linear"]
  self.weights       list of arrays, weights[l].shape == (n_in, n_out)
  self.biases        list of arrays, biases[l].shape  == (1, n_out)
  self.forward(X)    returns output and fills self._A (activations) and self._Z
"""
import json
import numpy as np


# ---------------------------------------------------------------- activations
def _act(name, z):
    if name == "sigmoid":
        return 1.0 / (1.0 + np.exp(-z))
    if name == "tanh":
        return np.tanh(z)
    if name == "relu":
        return np.maximum(0.0, z)
    if name == "linear":
        return z
    raise ValueError(f"unknown activation: {name}")


def _act_derivative(name, z, a):
    """Derivative of the activation, written in terms of z or its output a."""
    if name == "sigmoid":
        return a * (1.0 - a)
    if name == "tanh":
        return 1.0 - a ** 2
    if name == "relu":
        return (z > 0).astype(float)
    if name == "linear":
        return np.ones_like(z)
    raise ValueError(f"unknown activation: {name}")


class NeuralNetwork:
    # ------------------------------------------------ 1. architecture + forward
    def __init__(self, layer_sizes, activations=None, learning_rate=0.01,
                 epochs=200, batch_size=32, seed=42):
        self.layer_sizes = list(layer_sizes)
        n_layers = len(self.layer_sizes) - 1
        if activations is None:                      # hidden = tanh, output = linear
            activations = ["tanh"] * (n_layers - 1) + ["linear"]
        if len(activations) != n_layers:
            raise ValueError("need one activation per layer (excluding input)")
        self.activations = list(activations)

        # hyperparameters
        self.learning_rate = learning_rate
        self.epochs = epochs
        self.batch_size = batch_size
        self.seed = seed

        # Xavier-style initialisation
        rng = np.random.RandomState(seed)
        self.weights, self.biases = [], []
        for n_in, n_out in zip(self.layer_sizes[:-1], self.layer_sizes[1:]):
            limit = np.sqrt(6.0 / (n_in + n_out))
            self.weights.append(rng.uniform(-limit, limit, (n_in, n_out)))
            self.biases.append(np.zeros((1, n_out)))

        self.history = {"train_loss": [], "val_loss": []}

    def forward(self, X):
        """Forward propagation. Keeps Z and A of every layer for backprop."""
        self._A = [X]
        self._Z = []
        a = X
        for W, b, name in zip(self.weights, self.biases, self.activations):
            z = a @ W + b
            a = _act(name, z)
            self._Z.append(z)
            self._A.append(a)
        return a

    # ------------------------------------------------------ 2. backpropagation
    @staticmethod
    def mse(y_true, y_pred):
        return float(np.mean((y_true - y_pred) ** 2))

    def backward(self, y_true):
        """
        Backpropagation for the MSE loss. Must be called right after forward().
        Returns (grad_W, grad_b), one entry per layer.

        Loss  L = mean over (samples, outputs) of (y_pred - y)^2
        Output layer: delta = dL/da * f'(z)
        Hidden layer: delta_l = (delta_{l+1} @ W_{l+1}^T) * f'(z_l)
        Gradients:    dW_l = A_{l-1}^T @ delta_l      db_l = sum(delta_l)
        """
        n_layers = len(self.weights)
        m = y_true.shape[0]
        grad_W = [None] * n_layers
        grad_b = [None] * n_layers

        y_pred = self._A[-1]
        dA = 2.0 * (y_pred - y_true) / y_true.size   # dL/d(output)
        delta = dA * _act_derivative(self.activations[-1], self._Z[-1], self._A[-1])

        for l in range(n_layers - 1, -1, -1):
            grad_W[l] = self._A[l].T @ delta
            grad_b[l] = delta.sum(axis=0, keepdims=True)
            if l > 0:
                dA = delta @ self.weights[l].T
                delta = dA * _act_derivative(self.activations[l - 1],
                                             self._Z[l - 1], self._A[l])
        return grad_W, grad_b

    def _update(self, grad_W, grad_b):
        """Plain gradient descent step."""
        for l in range(len(self.weights)):
            self.weights[l] -= self.learning_rate * grad_W[l]
            self.biases[l] -= self.learning_rate * grad_b[l]

    # ---------------------------------------------------------- 3. training loop
    def train(self, X_train, y_train, X_val=None, y_val=None, verbose=True,
              patience=None):
        """
        Mini-batch gradient descent.
        If X_val/y_val are given, the validation loss is recorded each epoch.
        If patience is set, training stops when val loss has not improved for
        `patience` epochs and the best weights are restored.
        """
        rng = np.random.RandomState(self.seed)
        n = X_train.shape[0]
        self.history = {"train_loss": [], "val_loss": []}
        best_val, best_state, wait = np.inf, None, 0

        for epoch in range(1, self.epochs + 1):
            order = rng.permutation(n)                 # shuffle every epoch
            for start in range(0, n, self.batch_size):
                idx = order[start:start + self.batch_size]
                self.forward(X_train[idx])
                grad_W, grad_b = self.backward(y_train[idx])
                self._update(grad_W, grad_b)

            train_loss = self.mse(y_train, self.forward(X_train))
            self.history["train_loss"].append(train_loss)

            if X_val is not None:
                val_loss = self.mse(y_val, self.forward(X_val))
                self.history["val_loss"].append(val_loss)
                if patience is not None:
                    if val_loss < best_val - 1e-9:
                        best_val, wait = val_loss, 0
                        best_state = ([w.copy() for w in self.weights],
                                      [b.copy() for b in self.biases])
                    else:
                        wait += 1
                        if wait >= patience:
                            if verbose:
                                print(f"early stop at epoch {epoch}")
                            break

            if verbose and (epoch % max(1, self.epochs // 10) == 0 or epoch == 1):
                msg = f"epoch {epoch:4d}  train_mse={train_loss:.5f}"
                if X_val is not None:
                    msg += f"  val_mse={self.history['val_loss'][-1]:.5f}"
                print(msg)

        if best_state is not None:
            self.weights, self.biases = best_state
        return self.history

    # --------------------------------------------- 4. prediction + evaluation
    def predict(self, X):
        return self.forward(X)

    def evaluate(self, X, y_true, scaler_params=None):
        """
        Returns per-target and average MSE / RMSE / MAE / R2.
        If scaler_params (from scaler_params.json) is given, predictions and targets
        are converted back to the real units (kWh-like load values) first.
        """
        y_pred = self.predict(X)
        if scaler_params is not None:
            mean = np.array(scaler_params["y_scaler"]["mean"], dtype=float)
            scale = np.array(scaler_params["y_scaler"]["scale"], dtype=float)
            y_pred = y_pred * scale + mean
            y_true = y_true * scale + mean

        names = ["Y1_Heating_Load", "Y2_Cooling_Load"]
        result = {}
        for j in range(y_true.shape[1]):
            err = y_true[:, j] - y_pred[:, j]
            mse = float(np.mean(err ** 2))
            ss_tot = float(np.sum((y_true[:, j] - y_true[:, j].mean()) ** 2))
            result[names[j] if j < len(names) else f"Y{j+1}"] = {
                "MSE": mse,
                "RMSE": float(np.sqrt(mse)),
                "MAE": float(np.mean(np.abs(err))),
                "R2": float(1.0 - np.sum(err ** 2) / ss_tot) if ss_tot > 0 else 0.0,
            }
        result["Average"] = {k: float(np.mean([v[k] for v in result.values()]))
                             for k in ("MSE", "RMSE", "MAE", "R2")}
        return result

    # ------------------------------------------------------- 5. save and load
    def save(self, path):
        """Save architecture, hyperparameters, weights and history to a JSON file."""
        state = {
            "layer_sizes": self.layer_sizes,
            "activations": self.activations,
            "learning_rate": self.learning_rate,
            "epochs": self.epochs,
            "batch_size": self.batch_size,
            "seed": self.seed,
            "weights": [w.tolist() for w in self.weights],
            "biases": [b.tolist() for b in self.biases],
            "history": self.history,
        }
        with open(path, "w") as f:
            json.dump(state, f)

    @classmethod
    def load(cls, path):
        """Rebuild a network from a file written by save()."""
        with open(path) as f:
            state = json.load(f)
        net = cls(state["layer_sizes"], state["activations"],
                  state["learning_rate"], state["epochs"],
                  state["batch_size"], state["seed"])
        net.weights = [np.array(w) for w in state["weights"]]
        net.biases = [np.array(b) for b in state["biases"]]
        net.history = state.get("history", {"train_loss": [], "val_loss": []})
        return net
