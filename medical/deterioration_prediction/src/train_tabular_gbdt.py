"""Stage 1 Tabular GBDT Baseline (LightGBM & CatBoost) for PhysioNet 2019 Early Sepsis.

- Patient-level split on Hospital A (`training_setA`: 70% Train / 15% Val / 15% Test)
- External Cross-Hospital Validation on Hospital B (`training_setB`)
- Tunes operating threshold on Validation PhysioNet Utility Score
- Saves calibrated predictions for PyTorch Causal GRU Ensemble blending
"""

import argparse
from pathlib import Path
import sys
import warnings
import joblib
import numpy as np
import pandas as pd
import lightgbm as lgb
from catboost import CatBoostClassifier
from sklearn.calibration import IsotonicRegression

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = ROOT / "models"
REPORTS_DIR = ROOT / "reports"
sys.path.insert(0, str(ROOT / "src"))

from features_temporal import build_feature_table, get_patient_splits
from evaluate_clinical import evaluate_clinical_predictions

SEED = 42


def tune_utility_threshold(pids: np.ndarray, y_val: np.ndarray, p_val: np.ndarray) -> float:
    best_t, best_u = 0.5, -1.0
    for t in np.arange(0.05, 0.55, 0.05):
        m = evaluate_clinical_predictions(pids, y_val, p_val, threshold=float(t))
        if m["Utility_Score"] > best_u:
            best_u = m["Utility_Score"]
            best_t = float(t)
    return round(best_t, 3)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=str, default=None)
    parser.add_argument("--max-patients-a", type=int, default=6000, help="Patient cap for fast local run (None = all 20k)")
    parser.add_argument("--max-patients-b", type=int, default=3000, help="Hospital B external patient cap (None = all 20k)")
    args = parser.parse_args()

    raw_dir = Path(args.data_dir) if args.data_dir else (ROOT / "data" / "raw")
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    tr_files, va_files, te_files, ext_files = get_patient_splits(
        raw_dir, seed=SEED, max_patients_a=args.max_patients_a, max_patients_b=args.max_patients_b
    )
    print(f"Patient Splits | Train={len(tr_files)} | Val={len(va_files)} | Test_A={len(te_files)} | Ext_B={len(ext_files)}")

    tr_df, feat_cols, medians = build_feature_table(tr_files, train_medians=None)
    va_df, _, _ = build_feature_table(va_files, train_medians=medians)
    te_df, _, _ = build_feature_table(te_files, train_medians=medians)
    ex_df, _, _ = build_feature_table(ext_files, train_medians=medians)

    X_tr, y_tr = tr_df[feat_cols].to_numpy(), tr_df["SepsisLabel"].to_numpy()
    X_va, y_va = va_df[feat_cols].to_numpy(), va_df["SepsisLabel"].to_numpy()
    X_te, y_te = te_df[feat_cols].to_numpy(), te_df["SepsisLabel"].to_numpy()
    X_ex, y_ex = ex_df[feat_cols].to_numpy(), ex_df["SepsisLabel"].to_numpy()

    pos_rate = float(y_tr.mean())
    pos_weight = float((y_tr == 0).sum() / max((y_tr == 1).sum(), 1))
    print(f"Train Rows={len(tr_df):,} | Features={len(feat_cols)} | Sepsis Prevalence={pos_rate:.2%} | pos_weight={pos_weight:.1f}")

    results = {}

    # 1. LightGBM (imbalanced-aware + Isotonic calibration on Validation)
    lgbm = lgb.LGBMClassifier(
        n_estimators=1200, learning_rate=0.03, num_leaves=63,
        scale_pos_weight=min(pos_weight, 15.0),
        subsample=0.8, colsample_bytree=0.75, min_child_samples=50, reg_lambda=2.0,
        random_state=SEED, n_jobs=-1, verbosity=-1,
    )
    lgbm.fit(X_tr, y_tr, eval_set=[(X_va, y_va)], callbacks=[lgb.early_stopping(60, verbose=False)])
    iso_lgb = IsotonicRegression(out_of_bounds="clip").fit(lgbm.predict_proba(X_va)[:, 1], y_va)
    va_lgb = iso_lgb.predict(lgbm.predict_proba(X_va)[:, 1])
    te_lgb = iso_lgb.predict(lgbm.predict_proba(X_te)[:, 1])
    ex_lgb = iso_lgb.predict(lgbm.predict_proba(X_ex)[:, 1])

    thr_lgb = tune_utility_threshold(va_df["patient_id"].to_numpy(), y_va, va_lgb)
    results["LightGBM_HospA"] = evaluate_clinical_predictions(te_df["patient_id"].to_numpy(), y_te, te_lgb, thr_lgb, ages=te_df["Age"].to_numpy())
    results["LightGBM_HospB_Ext"] = evaluate_clinical_predictions(ex_df["patient_id"].to_numpy(), y_ex, ex_lgb, thr_lgb, ages=ex_df["Age"].to_numpy())

    # 2. CatBoost
    cb = CatBoostClassifier(
        iterations=1200, learning_rate=0.04, depth=6,
        scale_pos_weight=min(pos_weight, 15.0), eval_metric="AUC",
        random_seed=SEED, verbose=0,
    )
    cb.fit(X_tr, y_tr, eval_set=(X_va, y_va), early_stopping_rounds=80, verbose=False)
    iso_cb = IsotonicRegression(out_of_bounds="clip").fit(cb.predict_proba(X_va)[:, 1], y_va)
    va_cb = iso_cb.predict(cb.predict_proba(X_va)[:, 1])
    te_cb = iso_cb.predict(cb.predict_proba(X_te)[:, 1])
    ex_cb = iso_cb.predict(cb.predict_proba(X_ex)[:, 1])

    thr_cb = tune_utility_threshold(va_df["patient_id"].to_numpy(), y_va, va_cb)
    results["CatBoost_HospA"] = evaluate_clinical_predictions(te_df["patient_id"].to_numpy(), y_te, te_cb, thr_cb, ages=te_df["Age"].to_numpy())
    results["CatBoost_HospB_Ext"] = evaluate_clinical_predictions(ex_df["patient_id"].to_numpy(), y_ex, ex_cb, thr_cb, ages=ex_df["Age"].to_numpy())

    fi = pd.Series(lgbm.feature_importances_, index=feat_cols).sort_values(ascending=False).head(12)
    print("\n=== TOP 12 DETERIORATION FEATURES (LightGBM) ===")
    print(fi.to_string())

    joblib.dump({"lgbm": lgbm, "iso": iso_lgb, "feat_cols": feat_cols, "medians": medians, "threshold": thr_lgb}, MODELS_DIR / "sepsis_lgbm.pkl")
    cb.save_model(str(MODELS_DIR / "sepsis_catboost.cbm"))
    joblib.dump({"iso": iso_cb, "feat_cols": feat_cols, "medians": medians, "threshold": thr_cb}, MODELS_DIR / "sepsis_catboost_meta.pkl")

    np.savez(
        REPORTS_DIR / "preds_tabular.npz",
        va_pids=va_df["patient_id"].to_numpy(), te_pids=te_df["patient_id"].to_numpy(), ex_pids=ex_df["patient_id"].to_numpy(),
        y_va=y_va, y_te=y_te, y_ex=y_ex,
        va_lgb=va_lgb, te_lgb=te_lgb, ex_lgb=ex_lgb,
        va_cb=va_cb, te_cb=te_cb, ex_cb=ex_cb,
        te_ages=te_df["Age"].to_numpy(), ex_ages=ex_df["Age"].to_numpy(),
    )

    summary = pd.DataFrame({k: {m: v for m, v in vals.items() if m != "Age_AUROC_Slices"} for k, vals in results.items()}).T
    summary.to_csv(REPORTS_DIR / "sepsis_tabular_benchmark.csv")
    print("\n=== TABULAR SEPSIS BENCHMARK ===")
    print(summary.to_string())


if __name__ == "__main__":
    main()
