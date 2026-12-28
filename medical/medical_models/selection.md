# Medical Demand Forecasting — Model Selection Guide (`selection.md`)

## 1. Which Model Is Best? (Final Verdict)

All three remaining artifacts in `medical_models/` were trained on **`Train + Val` combined** (strictly embargoed, zero test leakage) and evaluated on the **untouched Test split (`2,304` sequences across 8 ATC medicine categories)**:

| Horizon | Best Model | Untouched Test Accuracy (`100% - WAPE`) | MAE | RMSE | Why It Wins |
| :--- | :--- | :---: | :---: | :---: | :--- |
| **28-Day (Monthly Planning)** | **🏆 `Top-2 Ensemble` (`50% CatBoost + 50% PyTorch BiGRU`)** | **83.48%** | **35.46** | **65.63** | Beats both single models on MAE, RMSE, and overall accuracy by balancing tree precision with sequence smoothness. |
| **7-Day (Weekly Reorder)** | **🏆 `CatBoost` (`top2_catboost_trainval.joblib`)** | **79.87%** | **10.81** | **18.99** | Strongest short-horizon tree accuracy (`84.47%` on `N02BE` Paracetamol, `83.35%` on `M01AB`). |
| **Best Single Deep Learning Model** | **`PyTorch ResidualBiGRU` (`top2_dl_bigru_trainval.pt`)** | **82.12%** *(28d)* / **77.74%** *(7d)* | 38.37 / 11.95 | 69.33 / 21.91 | Best on sparse `N05C` (**73.21%**) and `M01AB` (**90.90%**) with strong sequence generalization. |

---

## 2. How the Ensemble Works (Why There Is No Separate "Ensemble Training")

An **Ensemble** is not a separate 3rd neural network trained from scratch. Instead, [src/run_ensemble.py](file:///Users/bokkadhanaraju/Documents/Nexora/ml_models/medical_models/src/run_ensemble.py) loads the two already-trained top models and blends their predictions at inference time using [models/top2_ensemble_config.json](file:///Users/bokkadhanaraju/Documents/Nexora/ml_models/medical_models/models/top2_ensemble_config.json):

$$\hat{y}_{\text{Ensemble}} = 0.50 \times \hat{y}_{\text{CatBoost}} + 0.50 \times \hat{y}_{\text{PyTorch BiGRU}}$$

- **CatBoost** captures sharp calendar & lag thresholds (`lag_7`, `roll_mean_7`, `yoy_horizon_sum`).
- **PyTorch ResidualBiGRU** captures smooth 56-day temporal dynamics across all 8 medicine categories without overfitting single-day spikes.
- Combining them cancels out individual model errors, reducing 28-day MAE from `36.77` (`CatBoost`) and `38.37` (`PyTorch`) down to **`35.46`**.

---

## 3. Clean Directory Contents (`medical_models/`)

- **Saved Models (`models/`):**
  - `top2_catboost_trainval.joblib` — Retrained `CatBoost` models (`7d` & `28d`)
  - `top2_dl_bigru_trainval.pt` — Retrained `PyTorch ResidualBiGRU` weights (`MPS` / `CPU`)
  - `top2_ensemble_config.json` — Ensemble weights & routing config
- **Source Code (`src/`):**
  - `features_pharma.py` — Shared leakage-free causal feature pipeline
  - `train_deep_learning_mps.py` — PyTorch `ResidualBiGRUForecaster` architecture & sequence builder
  - `train_top2_dl_tv.py` — Trains PyTorch BiGRU on `Train + Val` combined
  - `train_top2_cb_and_eval.py` — Trains CatBoost on `Train + Val` combined & evaluates all 3
  - `run_ensemble.py` — Loads both top models and executes the 50/50 Ensemble
- **Verified Reports (`reports/`):**
  - `top2_trainval_7d_test_results.csv`
  - `top2_trainval_28d_test_results.csv`
  - `dl_tv_test_preds.parquet`
