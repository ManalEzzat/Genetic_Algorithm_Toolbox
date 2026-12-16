"""
Person 3 (Data & Evaluation) — Preprocessing & Evaluation Protocol
UCI Energy Efficiency Dataset (ENB2012_data.xlsx)
Neuro-Genetic Hybrid Soft Computing Project

Responsibilities covered:
1. Dataset verification & inspection (shape, missing/NaN/Inf, duplicates, stats).
2. Zero-leakage reproducible split (random_state=42):
   - Train:      536 rows (~70%)
   - Validation: 116 rows (~15%)
   - Test:       116 rows (~15%)
3. Feature & target standardization:
   - StandardScaler fit on X_train ONLY -> transform X_train, X_val, X_test.
   - StandardScaler fit on y_train ONLY -> transform y_train, y_val, y_test.
   - X6 (Orientation) and X8 (Glazing Area Distribution) kept in original integer-coded form.
4. Export processed .npy arrays, split indices, and scaler_params.json.
5. Standardized evaluation helper (MSE, RMSE, MAE, R^2 for Y1, Y2, and average)
   on inverse-transformed predictions.
"""

import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd


FEATURE_COLS = ["X1", "X2", "X3", "X4", "X5", "X6", "X7", "X8"]
TARGET_COLS = ["Y1", "Y2"]
ALL_COLS = FEATURE_COLS + TARGET_COLS

RANDOM_STATE = 42
TRAIN_SIZE = 536
VAL_SIZE = 116
TEST_SIZE = 116


def fit_standard_scaler(arr: np.ndarray) -> dict:
    """Compute mean and population std (ddof=0), matching sklearn StandardScaler."""
    mean = np.mean(arr, axis=0)
    scale = np.std(arr, axis=0, ddof=0)
    scale = np.where(scale == 0.0, 1.0, scale)
    return {"mean": mean, "scale": scale}


def transform_standard_scaler(arr: np.ndarray, scaler: dict) -> np.ndarray:
    """Standardize array using precomputed training-set mean and scale."""
    return (arr - scaler["mean"]) / scaler["scale"]


def inverse_transform_y(y_scaled: np.ndarray, scaler_params: dict) -> np.ndarray:
    """Inverse-transform scaled Y predictions back to original kWh/m^2 units."""
    mean = np.asarray(scaler_params["y_scaler"]["mean"], dtype=np.float64)
    scale = np.asarray(scaler_params["y_scaler"]["scale"], dtype=np.float64)
    return y_scaled * scale + mean


def compute_regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    """
    Compute MSE, RMSE, MAE, and R^2 on original-scale predictions:
    - Separately for Y1 (Heating Load) and Y2 (Cooling Load)
    - Multi-output average across Y1 and Y2
    """
    y_true = np.asarray(y_true, dtype=np.float64)
    y_pred = np.asarray(y_pred, dtype=np.float64)
    if y_true.shape != y_pred.shape or y_true.ndim != 2 or y_true.shape[1] != 2:
        raise ValueError(f"Expected shape (N, 2) for y_true and y_pred, got {y_true.shape} and {y_pred.shape}.")

    results = {}
    for idx, name in enumerate(["Y1_Heating_Load", "Y2_Cooling_Load"]):
        yt = y_true[:, idx]
        yp = y_pred[:, idx]
        err = yt - yp
        mse = float(np.mean(err ** 2))
        rmse = float(np.sqrt(mse))
        mae = float(np.mean(np.abs(err)))
        ss_res = float(np.sum(err ** 2))
        ss_tot = float(np.sum((yt - np.mean(yt)) ** 2))
        r2 = float(1.0 - (ss_res / ss_tot)) if ss_tot > 0 else 0.0
        results[name] = {"MSE": mse, "RMSE": rmse, "MAE": mae, "R2": r2}

    results["Multi_Output_Average"] = {
        metric: float(
            0.5 * (results["Y1_Heating_Load"][metric] + results["Y2_Cooling_Load"][metric])
        )
        for metric in ("MSE", "RMSE", "MAE", "R2")
    }
    return results


def inspect_dataset(df: pd.DataFrame) -> dict:
    """Verify shape, types, NaNs, Infs, duplicates, and descriptive statistics."""
    # Drop any completely empty trailing rows/columns if present
    df = df.dropna(how="all").dropna(axis=1, how="all")

    if list(df.columns) != ALL_COLS:
        raise ValueError(f"Unexpected columns {list(df.columns)}; expected {ALL_COLS}")
    if df.shape != (768, 10):
        raise ValueError(f"Unexpected shape {df.shape}; expected (768, 10)")

    numeric_check = {col: bool(pd.to_numeric(df[col], errors="coerce").notnull().all()) for col in ALL_COLS}
    nan_count = int(df.isna().sum().sum())
    inf_count = int(np.isinf(df.to_numpy(dtype=np.float64)).sum())
    dup_all = int(df.duplicated().sum())
    dup_features = int(df.duplicated(subset=FEATURE_COLS).sum())

    if not all(numeric_check.values()) or nan_count > 0 or inf_count > 0:
        raise ValueError(
            f"Data integrity check failed: numeric={numeric_check}, nan={nan_count}, inf={inf_count}"
        )

    stats = {}
    for col in ALL_COLS:
        s = df[col]
        stats[col] = {
            "min": float(s.min()),
            "max": float(s.max()),
            "mean": float(s.mean()),
            "std_sample": float(s.std(ddof=1)),
            "std_pop": float(s.std(ddof=0)),
        }

    return {
        "shape": list(df.shape),
        "nan_count": nan_count,
        "inf_count": inf_count,
        "all_numeric": all(numeric_check.values()),
        "duplicate_rows_all_cols": dup_all,
        "duplicate_rows_features": dup_features,
        "unique_X6": sorted(int(v) for v in df["X6"].unique()),
        "unique_X8": sorted(int(v) for v in df["X8"].unique()),
        "descriptive_stats": stats,
    }


def preprocess(input_path: Path, output_dir: Path) -> dict:
    """Run full inspection, zero-leakage split, scaling, and artifact export."""
    df = pd.read_excel(input_path)
    inspection = inspect_dataset(df)

    X = df[FEATURE_COLS].to_numpy(dtype=np.float64)
    y = df[TARGET_COLS].to_numpy(dtype=np.float64)

    # Reproducible permutation split with random_state=42 -> 536 / 116 / 116
    rng = np.random.RandomState(RANDOM_STATE)
    indices = rng.permutation(len(df))
    train_idx = indices[:TRAIN_SIZE]
    val_idx = indices[TRAIN_SIZE : TRAIN_SIZE + VAL_SIZE]
    test_idx = indices[TRAIN_SIZE + VAL_SIZE :]

    assert len(train_idx) == TRAIN_SIZE
    assert len(val_idx) == VAL_SIZE
    assert len(test_idx) == TEST_SIZE
    assert len(set(train_idx) & set(val_idx)) == 0
    assert len(set(train_idx) & set(test_idx)) == 0
    assert len(set(val_idx) & set(test_idx)) == 0

    X_train_raw, X_val_raw, X_test_raw = X[train_idx], X[val_idx], X[test_idx]
    y_train_raw, y_val_raw, y_test_raw = y[train_idx], y[val_idx], y[test_idx]

    # Fit scalers on TRAIN split ONLY (zero data leakage)
    x_scaler = fit_standard_scaler(X_train_raw)
    y_scaler = fit_standard_scaler(y_train_raw)

    X_train = transform_standard_scaler(X_train_raw, x_scaler)
    X_val = transform_standard_scaler(X_val_raw, x_scaler)
    X_test = transform_standard_scaler(X_test_raw, x_scaler)

    y_train = transform_standard_scaler(y_train_raw, y_scaler)
    y_val = transform_standard_scaler(y_val_raw, y_scaler)
    y_test = transform_standard_scaler(y_test_raw, y_scaler)

    output_dir.mkdir(parents=True, exist_ok=True)
    np.save(output_dir / "X_train.npy", X_train)
    np.save(output_dir / "X_val.npy", X_val)
    np.save(output_dir / "X_test.npy", X_test)
    np.save(output_dir / "y_train.npy", y_train)
    np.save(output_dir / "y_val.npy", y_val)
    np.save(output_dir / "y_test.npy", y_test)
    np.save(output_dir / "train_idx.npy", train_idx)
    np.save(output_dir / "val_idx.npy", val_idx)
    np.save(output_dir / "test_idx.npy", test_idx)

    scaler_params = {
        "dataset": "ENB2012_data.xlsx",
        "random_state": RANDOM_STATE,
        "splits": {
            "train_rows": TRAIN_SIZE,
            "val_rows": VAL_SIZE,
            "test_rows": TEST_SIZE,
        },
        "feature_names": FEATURE_COLS,
        "target_names": TARGET_COLS,
        "x_scaler": {
            "mean": x_scaler["mean"].tolist(),
            "scale": x_scaler["scale"].tolist(),
        },
        "y_scaler": {
            "mean": y_scaler["mean"].tolist(),
            "scale": y_scaler["scale"].tolist(),
        },
        "inspection": inspection,
    }

    with open(output_dir / "scaler_params.json", "w", encoding="utf-8") as f:
        json.dump(scaler_params, f, indent=2)

    return scaler_params


def main():
    parser = argparse.ArgumentParser(description="Preprocess ENB2012_data.xlsx with zero data leakage.")
    parser.add_argument(
        "--input",
        type=Path,
        default=Path("ENB2012_data.xlsx"),
        help="Path to ENB2012_data.xlsx",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("processed_data"),
        help="Directory to write processed .npy arrays and scaler_params.json",
    )
    args = parser.parse_args()
    params = preprocess(args.input, args.output_dir)
    print(f"Preprocessing complete -> {args.output_dir.resolve()}")
    print(f"Splits: train={params['splits']['train_rows']}, val={params['splits']['val_rows']}, test={params['splits']['test_rows']}")
    print(f"X_train mean: {[round(v, 6) for v in params['x_scaler']['mean']]}")
    print(f"X_train std:  {[round(v, 6) for v in params['x_scaler']['scale']]}")
    print(f"y_train mean: {[round(v, 6) for v in params['y_scaler']['mean']]}")
    print(f"y_train std:  {[round(v, 6) for v in params['y_scaler']['scale']]}")


if __name__ == "__main__":
    main()