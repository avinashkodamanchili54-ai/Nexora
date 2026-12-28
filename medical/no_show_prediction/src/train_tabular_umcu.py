"""UMCU-Methodology Tabular Benchmark for Patient Appointment No-Show Prediction.

Trains & compares on strict chronological 70% Train / 15% Val / 15% Test split:
1. UMCU HistGradientBoostingClassifier (with StratifiedGroupKFold patient check)
2. LightGBM Classifier
3. CatBoost Classifier

Evaluates ROC-AUC, PR-AUC, F1 (threshold tuned on Val), Brier Score (Calibration),
and saves Val/Test probabilities for pure-PyTorch MPS + Ensemble blending.
"""

import argparse
from pathlib import Path
import sys
import warnings
import joblib
import numpy as np
import pandas as pd
import mlflow
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedGroupKFold
import lightgbm as lgb
from catboost import CatBoostClassifier

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = ROOT / "models"
REPORTS_DIR = ROOT / "reports"
sys.path.insert(0, str(ROOT / "src"))

from features_umcu import load_brazil_no_show, load_mendeley_external

SEED = 42


def best_f1_threshold(y_val: np.ndarray, p_val: np.ndarray) -> float:
    best_t, best_f1 = 0.5, -1.0
    for t in np.arange(0.15, 0.75, 0.02):
        f1 = f1_score(y_val, (p_val >= t).astype(int), zero_division=0)
        if f1 > best_f1:
            best_f1 = f1
            best_t = float(t)
    return round(best_t, 2)


def eval_binary(y_true: np.ndarray, probs: np.ndarray, threshold: float) -> dict:
    preds = (probs >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, preds).ravel()
    return {
        "ROC_AUC": round(float(roc_auc_score(y_true, probs)), 4),
        "PR_AUC": round(float(average_precision_score(y_true, probs)), 4),
        "F1": round(float(f1_score(y_true, preds, zero_division=0)), 4),
        "Precision": round(float(precision_score(y_true, preds, zero_division=0)), 4),
        "Recall": round(float(recall_score(y_true, preds, zero_division=0)), 4),
        "Brier": round(float(brier_score_loss(y_true, probs)), 4),
        "Threshold": threshold,
        "TN_FP_FN_TP": f"{tn}/{fp}/{fn}/{tp}",
    }


def run_mendeley_track(data_dir: str | None) -> dict:
    df = load_mendeley_external(data_dir=data_dir)
    n = len(df)
    tr_end, va_end = int(0.70 * n), int(0.85 * n)

    cat_cols = ["specialty", "appointment_shift", "rain_intensity", "heat_intensity", "city"]
    num_cols = [
        "Age", "Gender_idx", "appt_dow", "appt_month", "is_weekend", "appt_hour",
        "under_12_years_old", "over_60_years_old", "patient_needs_companion",
        "rainy_day_before", "storm_day_before",
        "average_temp_day", "average_rain_day", "max_temp_day", "max_rain_day",
    ]
    tr_df = df.iloc[:tr_end].copy()
    global_rate = float(tr_df["target"].mean())
    sp_stats = tr_df.groupby("specialty")["target"].agg(sp_count="count", sp_sum="sum").reset_index()
    sp_stats["sp_noshow_rate"] = (sp_stats["sp_sum"] + 20.0 * global_rate) / (sp_stats["sp_count"] + 20.0)
    df = df.merge(sp_stats[["specialty", "sp_noshow_rate"]], on="specialty", how="left")
    df["sp_noshow_rate"] = df["sp_noshow_rate"].fillna(global_rate)
    num_cols = num_cols + ["sp_noshow_rate"]

    for c in cat_cols:
        df[c] = df[c].astype(str).astype("category")

    all_cols = num_cols + cat_cols
    X_tr, y_tr = df.iloc[:tr_end][all_cols], df.iloc[:tr_end]["target"].to_numpy()
    X_va, y_va = df.iloc[tr_end:va_end][all_cols], df.iloc[tr_end:va_end]["target"].to_numpy()
    X_te, y_te = df.iloc[va_end:][all_cols], df.iloc[va_end:]["target"].to_numpy()

    res = {}
    hgb = HistGradientBoostingClassifier(max_iter=350, learning_rate=0.04, max_leaf_nodes=63, min_samples_leaf=30, random_state=SEED)
    hgb.fit(X_tr[num_cols], y_tr)
    va_hgb = hgb.predict_proba(X_va[num_cols])[:, 1]
    te_hgb = hgb.predict_proba(X_te[num_cols])[:, 1]
    res["Mendeley_UMCU_HistGB"] = eval_binary(y_te, te_hgb, best_f1_threshold(y_va, va_hgb))

    lgbm = lgb.LGBMClassifier(n_estimators=1000, learning_rate=0.03, num_leaves=63, subsample=0.8, colsample_bytree=0.8, random_state=SEED, n_jobs=-1, verbosity=-1)
    lgbm.fit(X_tr, y_tr, eval_set=[(X_va, y_va)], callbacks=[lgb.early_stopping(60, verbose=False)])
    va_lgb = lgbm.predict_proba(X_va)[:, 1]
    te_lgb = lgbm.predict_proba(X_te)[:, 1]
    res["Mendeley_LightGBM"] = eval_binary(y_te, te_lgb, best_f1_threshold(y_va, va_lgb))

    cb_tr, cb_va, cb_te = X_tr.copy(), X_va.copy(), X_te.copy()
    for d in (cb_tr, cb_va, cb_te):
        for c in cat_cols:
            d[c] = d[c].astype(str)
    cb = CatBoostClassifier(iterations=1200, learning_rate=0.04, depth=6, eval_metric="AUC", random_seed=SEED, verbose=0)
    cb.fit(cb_tr, y_tr, cat_features=cat_cols, eval_set=(cb_va, y_va), early_stopping_rounds=80, verbose=False)
    va_cb = cb.predict_proba(cb_va)[:, 1]
    te_cb = cb.predict_proba(cb_te)[:, 1]
    res["Mendeley_CatBoost"] = eval_binary(y_te, te_cb, best_f1_threshold(y_va, va_cb))

    joblib.dump(lgbm, MODELS_DIR / "mendeley_lgbm.pkl")
    cb.save_model(str(MODELS_DIR / "mendeley_catboost.cbm"))
    np.savez(REPORTS_DIR / "preds_tabular_mendeley.npz", y_va=y_va, y_te=y_te, va_lgb=va_lgb, te_lgb=te_lgb, va_cb=va_cb, te_cb=te_cb)
    print("\n=== TRACK B (MENDELEY 49,593 REHAB) TABULAR BENCHMARK ===")
    print(pd.DataFrame(res).T.to_string())
    return res


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=str, default=None)
    parser.add_argument("--include-mendeley-track", action="store_true")
    args = parser.parse_args()

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    df = load_brazil_no_show(data_dir=args.data_dir)
    n = len(df)
    tr_end = int(0.70 * n)
    va_end = int(0.85 * n)

    # Train-only Neighbourhood target encoding + frequency (leak-free!)
    tr_df = df.iloc[:tr_end].copy()
    global_rate = float(tr_df["target"].mean())
    nb_stats = (
        tr_df.groupby("Neighbourhood")["target"]
        .agg(nb_count="count", nb_sum="sum")
        .reset_index()
    )
    # Smoothed empirical Bayes rate (m=20)
    nb_stats["nb_noshow_rate"] = (nb_stats["nb_sum"] + 20.0 * global_rate) / (nb_stats["nb_count"] + 20.0)
    df = df.merge(nb_stats[["Neighbourhood", "nb_noshow_rate", "nb_count"]], on="Neighbourhood", how="left")
    df["nb_noshow_rate"] = df["nb_noshow_rate"].fillna(global_rate)
    df["nb_count"] = df["nb_count"].fillna(0.0)
    df["Neighbourhood_cat"] = df["Neighbourhood"].astype("category")

    num_cols = [
        "Age", "Gender_idx", "Scholarship", "Hipertension", "Diabetes",
        "Alcoholism", "Handcap", "SMS_received",
        "lead_time_days", "is_same_day", "sched_hour", "appt_dow", "appt_month", "is_weekend",
        "prev_no_show", "earlier_appointments", "prev_no_show_perc", "days_since_last_appt",
        "nb_noshow_rate", "nb_count",
    ]
    all_cols = num_cols + ["Neighbourhood_cat"]

    X_tr, y_tr = df.iloc[:tr_end][all_cols], df.iloc[:tr_end]["target"].to_numpy()
    X_va, y_va = df.iloc[tr_end:va_end][all_cols], df.iloc[tr_end:va_end]["target"].to_numpy()
    X_te, y_te = df.iloc[va_end:][all_cols], df.iloc[va_end:]["target"].to_numpy()

    # UMCU StratifiedGroupKFold check on Train (grouped by PatientId)
    sgkf = StratifiedGroupKFold(n_splits=5)
    groups_tr = df.iloc[:tr_end]["PatientId"].to_numpy()
    cv_aucs = []
    for tr_idx, val_idx in sgkf.split(X_tr[num_cols], y_tr, groups_tr):
        m_cv = HistGradientBoostingClassifier(max_iter=250, learning_rate=0.05, max_leaf_nodes=31, random_state=SEED)
        m_cv.fit(X_tr[num_cols].iloc[tr_idx], y_tr[tr_idx])
        p_cv = m_cv.predict_proba(X_tr[num_cols].iloc[val_idx])[:, 1]
        cv_aucs.append(roc_auc_score(y_tr[val_idx], p_cv))
    print(f"UMCU 5-Fold StratifiedGroupKFold ROC-AUC: {np.mean(cv_aucs):.4f} +/- {np.std(cv_aucs):.4f}")

    exp_dir = ROOT / "experiments"
    exp_dir.mkdir(parents=True, exist_ok=True)
    mlflow.set_tracking_uri(f"sqlite:///{exp_dir / 'mlflow.db'}")
    mlflow.set_experiment("no_show_prediction")

    results = {}

    # 1. UMCU HistGradientBoostingClassifier
    hgb = HistGradientBoostingClassifier(max_iter=400, learning_rate=0.04, max_leaf_nodes=63, min_samples_leaf=40, random_state=SEED)
    hgb.fit(X_tr[num_cols], y_tr)
    va_hgb = hgb.predict_proba(X_va[num_cols])[:, 1]
    te_hgb = hgb.predict_proba(X_te[num_cols])[:, 1]
    results["UMCU_HistGB"] = eval_binary(y_te, te_hgb, best_f1_threshold(y_va, va_hgb))

    # 2. LightGBM
    lgbm = lgb.LGBMClassifier(
        n_estimators=1200, learning_rate=0.03, num_leaves=63,
        subsample=0.8, colsample_bytree=0.8, min_child_samples=40,
        random_state=SEED, n_jobs=-1, verbosity=-1,
    )
    lgbm.fit(X_tr, y_tr, eval_set=[(X_va, y_va)], callbacks=[lgb.early_stopping(60, verbose=False)])
    va_lgb = lgbm.predict_proba(X_va)[:, 1]
    te_lgb = lgbm.predict_proba(X_te)[:, 1]
    results["LightGBM"] = eval_binary(y_te, te_lgb, best_f1_threshold(y_va, va_lgb))

    # 3. CatBoost
    cb_tr, cb_va, cb_te = X_tr.copy(), X_va.copy(), X_te.copy()
    for d in (cb_tr, cb_va, cb_te):
        d["Neighbourhood_cat"] = d["Neighbourhood_cat"].astype(str)
    cb = CatBoostClassifier(
        iterations=1500, learning_rate=0.04, depth=6, eval_metric="AUC",
        random_seed=SEED, verbose=0,
    )
    cb.fit(cb_tr, y_tr, cat_features=["Neighbourhood_cat"], eval_set=(cb_va, y_va), early_stopping_rounds=80, verbose=False)
    va_cb = cb.predict_proba(cb_va)[:, 1]
    te_cb = cb.predict_proba(cb_te)[:, 1]
    results["CatBoost"] = eval_binary(y_te, te_cb, best_f1_threshold(y_va, va_cb))

    joblib.dump(hgb, MODELS_DIR / "umcu_histgb.pkl")
    joblib.dump(lgbm, MODELS_DIR / "noshow_lgbm.pkl")
    cb.save_model(str(MODELS_DIR / "noshow_catboost.cbm"))
    joblib.dump({"nb_stats": nb_stats, "global_rate": global_rate, "num_cols": num_cols}, MODELS_DIR / "feature_artifacts.pkl")

    np.savez(
        REPORTS_DIR / "preds_tabular.npz",
        y_va=y_va, y_te=y_te,
        va_hgb=va_hgb, te_hgb=te_hgb,
        va_lgb=va_lgb, te_lgb=te_lgb,
        va_cb=va_cb, te_cb=te_cb,
    )

    with mlflow.start_run(run_name="tabular_umcu_benchmark"):
        mlflow.log_metric("cv_group_roc_auc", float(np.mean(cv_aucs)))
        for mname, m in results.items():
            for k, v in m.items():
                if isinstance(v, (int, float)):
                    mlflow.log_metric(f"{mname}_{k}", float(v))

    if args.include_mendeley_track:
        res_m = run_mendeley_track(args.data_dir)
        results.update(res_m)

    summary = pd.DataFrame(results).T
    summary.to_csv(REPORTS_DIR / "noshow_tabular_benchmark.csv")
    print("\n=== TABULAR NO-SHOW BENCHMARK (UNTOUCHED CHRONOLOGICAL TEST) ===")
    print(summary.to_string())


if __name__ == "__main__":
    main()
