"""
Team Handoff & Standardized Evaluation Template (Persons 1, 2, 4, 5)
Neuro-Genetic Hybrid Soft Computing Project — UCI Energy Efficiency (ENB2012)

Usage:
    Load pre-split, zero-leakage standardized arrays from ../Processed_Data/,
    compute GA validation fitness, and evaluate final models on inverse-transformed
    test predictions using Person 3's standardized metrics.
"""

import json
from pathlib import Path
import numpy as np
from Preprocess import inverse_transform_y, compute_regression_metrics


DATA_DIR = Path(__file__).resolve().parent.parent / "Processed_Data"


def load_processed_data(data_dir: Path = DATA_DIR) -> dict:
    """Load all 9 processed NumPy arrays and scaler_params.json."""
    with open(data_dir / "scaler_params.json", "r", encoding="utf-8") as f:
        scaler_params = json.load(f)

    return {
        "X_train": np.load(data_dir / "X_train.npy"),
        "X_val": np.load(data_dir / "X_val.npy"),
        "X_test": np.load(data_dir / "X_test.npy"),
        "y_train": np.load(data_dir / "y_train.npy"),
        "y_val": np.load(data_dir / "y_val.npy"),
        "y_test": np.load(data_dir / "y_test.npy"),
        "train_idx": np.load(data_dir / "train_idx.npy"),
        "val_idx": np.load(data_dir / "val_idx.npy"),
        "test_idx": np.load(data_dir / "test_idx.npy"),
        "scaler_params": scaler_params,
    }


def compute_ga_fitness(y_val_true_scaled: np.ndarray, y_val_pred_scaled: np.ndarray) -> float:
    """
    Non-negative maximization fitness for Assignment 1 GA Toolbox (Person 4).
    Evaluated strictly on the 116-row validation split (never X_test/y_test).
    """
    val_mse = float(np.mean((y_val_true_scaled - y_val_pred_scaled) ** 2))
    return 1.0 / (1.0 + val_mse)


def evaluate_on_test_set(
    y_test_scaled: np.ndarray,
    y_pred_scaled: np.ndarray,
    scaler_params: dict,
) -> dict:
    """
    Inverse-transform scaled predictions back to kWh/m^2 and compute
    MSE, RMSE, MAE, and R^2 for Y1 (Heating), Y2 (Cooling), and Average.
    """
    y_true_orig = inverse_transform_y(y_test_scaled, scaler_params)
    y_pred_orig = inverse_transform_y(y_pred_scaled, scaler_params)
    return compute_regression_metrics(y_true_orig, y_pred_orig)


if __name__ == "__main__":
    bundle = load_processed_data()
    print("Loaded shapes:")
    for key in ["X_train", "X_val", "X_test", "y_train", "y_val", "y_test"]:
        print(f"  {key:8s}: {bundle[key].shape}")
