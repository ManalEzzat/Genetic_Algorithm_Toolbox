# Data & Evaluation

**Project:** Building Heating and Cooling Load Prediction using a Neuro-Genetic Hybrid System  
**Dataset:** UCI Energy Efficiency (`ENB2012_data.xlsx`, Dataset ID 242 — Tsanas & Xifara, 2012)  
**Source:** [UCI Energy Efficiency Dataset](https://archive.ics.uci.edu/dataset/242/energy%2Befficiency)

---

## 1. Problem Definition

The project addresses a supervised regression problem: estimate the heating and cooling load requirements of a building design from its architectural and geometric parameters. The model receives **eight input features** and predicts **two continuous target values**:

- **Heating Load (`Y1`)**
- **Cooling Load (`Y2`)**

> **Scope Note:** The intended use is to estimate the energy-load requirements represented by the dataset for simulated building designs. This project does not claim to predict the measured electricity consumption of occupied real-world buildings.

---

## 2. Dataset Selection and Source

**Selected Dataset:** Energy Efficiency (UCI Machine Learning Repository, Dataset ID 242)

| Dataset Property | Verified Description |
| :--- | :--- |
| **Number of instances** | 768 samples |
| **Input features** | 8 |
| **Output targets** | 2 continuous responses |
| **Feature types** | Integer and real-valued |
| **Original data basis** | 12 building shapes and configurations simulated using Ecotect |
| **Dataset file** | `ENB2012_data.xlsx` |

---

## 3. Directory Structure

```text
Person3_Data_and_Evaluation/
├── README.md
├── 01_Code/
│   ├── Preprocess.py                  # Full dataset inspection, zero-leakage split, scaling, and evaluation helpers
│   └── team_handoff_template.py       # Ready-to-use loader, GA fitness helper, and test-set evaluation wrapper
├── 02_Processed_Data/
│   ├── X_train.npy                    # Shape (536, 8), float64 — standardized on train split only
│   ├── X_val.npy                      # Shape (116, 8), float64 — transformed using train scaler
│   ├── X_test.npy                     # Shape (116, 8), float64 — transformed using train scaler
│   ├── y_train.npy                    # Shape (536, 2), float64 — standardized Y1 & Y2 on train split only
│   ├── y_val.npy                      # Shape (116, 2), float64 — transformed using train y_scaler
│   ├── y_test.npy                     # Shape (116, 2), float64 — transformed using train y_scaler
│   ├── train_idx.npy                  # Shape (536,), int64   — permutation indices (random_state=42)
│   ├── val_idx.npy                    # Shape (116,), int64   — permutation indices (random_state=42)
│   ├── test_idx.npy                   # Shape (116,), int64   — permutation indices (random_state=42)
│   └── scaler_params.json             # Train means, scales, split sizes, and full inspection statistics
└── 03_Documentation_and_Specs/
    ├── Person3_Dataset_and_Preprocessing_Guide.pdf
    └── Person3_Data_Preprocessing_and_Evaluation_Spec.html
```

---

## 4. Key Protocol Summary

1. **Data Integrity:** 768 simulated building instances × 10 numeric columns (`X1`–`X8` inputs, `Y1`–`Y2` targets), 0 missing/NaN/Inf values, 0 duplicate rows.
2. **Zero-Leakage Split (`random_state=42`):**
   - **Train:** 536 rows (~70%) — fit NN parameters & scalers only.
   - **Validation:** 116 rows (~15%) — tune hyperparameters & evaluate GA fitness (`1.0 / (1.0 + val_mse)`).
   - **Test:** 116 rows (~15%) — held out strictly for final evaluation after inverse transformation (`y_scaled * scale + mean`).
3. **Categorical Integer Encoding:** `X6` (Orientation: `[2, 3, 4, 5]`) and `X8` (Glazing Area Distribution: `[0..5]`) are preserved in their original integer-coded representation (8 total input features).
4. **Raw Dataset Note:** Place the raw UCI `ENB2012_data.xlsx` file in the working directory if re-running `Preprocess.py` from scratch; all 10 processed output files in `02_Processed_Data/` are already pre-generated and verified.

---

## 5. Variable Definitions

| Variable | Role | Type | Description |
| :--- | :--- | :--- | :--- |
| `X1` | Feature | Continuous | Relative Compactness |
| `X2` | Feature | Continuous | Surface Area |
| `X3` | Feature | Continuous | Wall Area |
| `X4` | Feature | Continuous | Roof Area |
| `X5` | Feature | Continuous | Overall Height |
| `X6` | Feature | Integer | Orientation |
| `X7` | Feature | Continuous | Glazing Area |
| `X8` | Feature | Integer | Glazing Area Distribution |
| `Y1` | Target | Continuous | Heating Load |
| `Y2` | Target | Continuous | Cooling Load |

---

## 6. References

1. Tsanas, A., & Xifara, A. (2012). *Energy Efficiency* [Dataset]. UCI Machine Learning Repository. [https://doi.org/10.24432/C51307](https://doi.org/10.24432/C51307)
2. Tsanas, A., & Xifara, A. (2012). Accurate quantitative estimation of energy performance of residential buildings using statistical machine learning tools. *Energy and Buildings*, 49, 560–567. [https://doi.org/10.1016/j.enbuild.2012.03.003](https://doi.org/10.1016/j.enbuild.2012.03.003)