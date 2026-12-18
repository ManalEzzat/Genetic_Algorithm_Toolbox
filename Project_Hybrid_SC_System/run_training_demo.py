"""Demo + checks for the Training & Model Management part."""
import json
from pathlib import Path
import numpy as np
from neural_network import NeuralNetwork

DATA = Path(__file__).resolve().parent / "Processed_Data"
load = lambda n: np.load(DATA / f"{n}.npy", allow_pickle=False)
X_train, y_train = load("X_train"), load("y_train")
X_val, y_val = load("X_val"), load("y_val")
X_test, y_test = load("X_test"), load("y_test")
scaler = json.load(open(DATA / "scaler_params.json"))


def gradient_check():
    """Compare backprop gradients to numerical ones on a tiny net."""
    net = NeuralNetwork([8, 5, 2], ["tanh", "linear"])
    X, y = X_train[:10], y_train[:10]
    net.forward(X)
    gW, _ = net.backward(y)
    eps, worst = 1e-6, 0.0
    for l in range(len(net.weights)):
        for i in range(net.weights[l].shape[0]):
            for j in range(net.weights[l].shape[1]):
                old = net.weights[l][i, j]
                net.weights[l][i, j] = old + eps
                up = net.mse(y, net.forward(X))
                net.weights[l][i, j] = old - eps
                down = net.mse(y, net.forward(X))
                net.weights[l][i, j] = old
                worst = max(worst, abs((up - down) / (2 * eps) - gW[l][i, j]))
    print(f"gradient check: max |numeric - backprop| = {worst:.2e}")
    assert worst < 1e-6


if __name__ == "__main__":
    gradient_check()

    net = NeuralNetwork([8, 16, 8, 2], ["tanh", "tanh", "linear"],
                        learning_rate=0.05, epochs=300, batch_size=32)
    net.train(X_train, y_train, X_val, y_val, patience=40)

    print("\nTest metrics (real units):")
    for k, v in net.evaluate(X_test, y_test, scaler).items():
        print(f"  {k:16s}", {m: round(x, 4) for m, x in v.items()})

    net.save("trained_model.json")
    loaded = NeuralNetwork.load("trained_model.json")
    same = np.allclose(net.predict(X_test), loaded.predict(X_test))
    print("\nsave/load gives identical predictions:", same)
    assert same
