"""No-Show v2 Tabular Benchmark: Train-Only EDA + Cleaning + Imbalanced Calibration."""

import argparse
from pathlib import Path
import sys
import warnings
import joblib
import numpy as np
import pandas as pd
import mlflow
from sklearn.calibration import IsotonicRegression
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

from eda_and_cleaning import fit_clean_transform, run_train_only_eda, save_eda_report
from features_umcu_v2 import load_brazil_v2, load_mendeley_v2

SEED = 42


def best_f1_threshold(y_val: np.ndarray, p_val: np.ndarray) -> float:
    best_t, best_f1 = 0.5, -1.0
    for t in np.arange(0.12, 0.75, 0.02):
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


def run_mendeley_v2_track(data_dir: str | None) -> tuple[dict, dict]:
    df = load_mendeley_v2(data_dir=data_dir)
    n = len(df)
    tr_end, va_end = int(0.70 * n), int(0.85 * n)
    tr_raw, va_raw, te_raw = df.iloc[:tr_end].copy(), df.iloc[tr_end:va_end].copy(), df.iloc[va_end:].copy()

    eda_m = run_train_only_eda(tr_raw, target_col="target", name="Mendeley_Rehab_49k")
    winsor_cols = ["Age", "average_temp_day", "average_rain_day", "max_temp_day", "max_rain_day", "daily_clinic_load"]
    tr_c, va_c, te_c, _ = fit_clean_transform(tr_raw, va_raw, te_raw, winsor_cols)
    df = pd.concat([tr_c, va_c, te_c], axis=0).reset_index(drop=True)

    global_rate = float(tr_c["target"].mean())
    sp_stats = tr_c.groupby("specialty")["target"].agg(sp_count="count", sp_sum="sum").reset_index()
    sp_stats["sp_noshow_rate"] = (sp_stats["sp_sum"] + 20.0 * global_rate) / (sp_stats["sp_count"] + 20.0)
    df = df.merge(sp_stats[["specialty", "sp_noshow_rate"]], on="specialty", how="left")
    df["sp_noshow_rate"] = df["sp_noshow_rate"].fillna(global_rate)

    cat_cols = ["specialty", "appointment_shift", "rain_intensity", "heat_intensity", "city"]
    for c in cat_cols:
        df[c] = df[c].astype(str).astype("category")

    num_cols = [
        "Age", "Age_was_missing", "Gender_idx", "appt_dow", "appt_month", "appt_dom",
        "is_weekend", "sin_dow", "cos_dow", "appt_hour",
        "under_12_years_old", "over_60_years_old", "patient_needs_companion",
        "rainy_day_before", "storm_day_before", "is_extreme_weather",
        "average_temp_day", "average_rain_day", "max_temp_day", "max_rain_day",
        "temp_range_day", "rain_spike_day", "daily_clinic_load_log1p", "sp_noshow_rate",
    ]
    all_cols = num_cols + cat_cols
    X_tr, y_tr = df.iloc[:tr_end][all_cols], df.iloc[:tr_end]["target"].to_numpy()
    X_va, y_va = df.iloc[tr_end:va_end][all_cols], df.iloc[tr_end:va_end]["target"].to_numpy()
    X_te, y_te = df.iloc[va_end:][all_cols], df.iloc[va_end:]["target"].to_numpy()

    res = {}
    lgbm = lgb.LGBMClassifier(n_estimators=1000, learning_rate=0.03, num_leaves=63, subsample=0.8, colsample_bytree=0.8, random_state=SEED, n_jobs=-1, verbosity=-1)
    lgbm.fit(X_tr, y_tr, eval_set=[(X_va, y_va)], callbacks=[lgb.early_stopping(60, verbose=False)])
    va_lgb, te_lgb = lgbm.predict_proba(X_va)[:, 1], lgbm.predict_proba(X_te)[:, 1]
    res["Mendeley_v2_LightGBM"] = eval_binary(y_te, te_lgb, best_f1_threshold(y_va, va_lgb))

    cb_tr, cb_va, cb_te = X_tr.copy(), X_va.copy(), X_te.copy()
    for d in (cb_tr, cb_va, cb_te):
        for c in cat_cols:
            d[c] = d[c].astype(str)
    cb = CatBoostClassifier(iterations=1200, learning_rate=0.04, depth=6, eval_metric="AUC", random_seed=SEED, verbose=0)
    cb.fit(cb_tr, y_tr, cat_features=cat_cols, eval_set=(cb_va, y_va), early_stopping_rounds=80, verbose=False)
    va_cb, te_cb = cb.predict_proba(cb_va)[:, 1], cb.predict_proba(cb_te)[:, 1]
    res["Mendeley_v2_CatBoost"] = eval_binary(y_te, te_cb, best_f1_threshold(y_va, va_cb))

    np.savez(REPORTS_DIR / "preds_tabular_mendeley_v2.npz", y_va=y_va, y_te=y_te, va_lgb=va_lgb, te_lgb=te_lgb, va_cb=va_cb, te_cb=te_cb)
    return res, eda_m


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=str, default=None)
    parser.add_argument("--include-mendeley-track", action="store_true")
    args = parser.parse_args()

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    df = load_brazil_v2(data_dir=args.data_dir)
    n = len(df)
    tr_end, va_end = int(0.70 * n), int(0.85 * n)
    tr_raw, va_raw, te_raw = df.iloc[:tr_end].copy(), df.iloc[tr_end:va_end].copy(), df.iloc[va_end:].copy()

    eda_brazil = run_train_only_eda(tr_raw, target_col="target", name="Brazil_110k_v2")
    print("=== TRAIN-ONLY EDA (BRAZIL v2) ===")
    print(eda_brazil)

    # Leakage-safe cleaning & winsorization fit on Train only
    winsor_cols = ["Age", "lead_time_days", "nb_day_load", "patient_mean_lead_prior"]
    tr_c, va_c, te_c, clean_stats = fit_clean_transform(tr_raw, va_raw, te_raw, winsor_cols)
    df = pd.concat([tr_c, va_c, te_c], axis=0).reset_index(drop=True)

    # Train-only Neighbourhood target encoding
    global_rate = float(tr_c["target"].mean())
    nb_stats = tr_c.groupby("Neighbourhood")["target"].agg(nb_count="count", nb_sum="sum").reset_index()
    nb_stats["nb_noshow_rate"] = (nb_stats["nb_sum"] + 20.0 * global_rate) / (nb_stats["nb_count"] + 20.0)
    df = df.merge(nb_stats[["Neighbourhood", "nb_noshow_rate", "nb_count"]], on="Neighbourhood", how="left")
    df["nb_noshow_rate"] = df["nb_noshow_rate"].fillna(global_rate)
    df["nb_count"] = df["nb_count"].fillna(0.0)
    df["Neighbourhood_cat"] = df["Neighbourhood"].astype(str).astype("category")

    num_cols = [
        "Age", "Age_was_missing", "age_is_invalid", "young_adult_flag",
        "Gender_idx", "Scholarship", "Hipertension", "Diabetes", "Alcoholism", "Handcap", "has_handcap", "chronic_burden",
        "SMS_received", "sms_x_long_lead", "age_x_lead_log1p",
        "lead_time_days", "lead_time_log1p", "lead_time_bucket", "lead_time_negative_artifact", "is_same_day",
        "sched_hour", "appt_dow", "appt_month", "appt_dom", "is_weekend", "is_month_start", "is_month_end",
        "sin_dow", "cos_dow", "sin_dom", "cos_dom",
        "patient_appts_same_day", "nb_day_load", "nb_day_load_log1p",
        "prev_no_show", "earlier_appointments", "is_first_appointment", "prev_no_show_perc",
        "last_appt_was_noshow", "prev_noshow_ewm", "prev_show_streak",
        "patient_mean_lead_prior", "lead_time_vs_patient_avg", "same_day_ratio_prior", "days_since_last_appt",
        "nb_noshow_rate", "nb_count",
    ]
    all_cols = num_cols + ["Neighbourhood_cat"]

    X_tr, y_tr = df.iloc[:tr_end][all_cols], df.iloc[:tr_end]["target"].to_numpy()
    X_va, y_va = df.iloc[tr_end:va_end][all_cols], df.iloc[tr_end:va_end]["target"].to_numpy()
    X_te, y_te = df.iloc[va_end:][all_cols], df.iloc[va_end:]["target"].to_numpy()

    # 5-fold StratifiedGroupKFold check
    sgkf = StratifiedGroupKFold(n_splits=5)
    groups_tr = df.iloc[:tr_end]["PatientId"].to_numpy()
    cv_aucs = []
    for tr_idx, val_idx in sgkf.split(X_tr[num_cols], y_tr, groups_tr):
        m_cv = HistGradientBoostingClassifier(max_iter=250, learning_rate=0.05, max_leaf_nodes=31, random_state=SEED)
        m_cv.fit(X_tr[num_cols].iloc[tr_idx], y_tr[tr_idx])
        cv_aucs.append(roc_auc_score(y_tr[val_idx], m_cv.predict_proba(X_tr[num_cols].iloc[val_idx])[:, 1]))
    print(f"UMCU v2 5-Fold StratifiedGroupKFold ROC-AUC: {np.mean(cv_aucs):.4f} +/- {np.std(cv_aucs):.4f}")

    results = {}

    # 1. UMCU HistGB
    hgb = HistGradientBoostingClassifier(max_iter=500, learning_rate=0.03, max_leaf_nodes=63, min_samples_leaf=40, random_state=SEED)
    hgb.fit(X_tr[num_cols], y_tr)
    va_hgb, te_hgb = hgb.predict_proba(X_va[num_cols])[:, 1], hgb.predict_proba(X_te[num_cols])[:, 1]
    results["Brazil_v2_UMCU_HistGB"] = eval_binary(y_te, te_hgb, best_f1_threshold(y_va, va_hgb))

    # 2. LightGBM (standard + Isotonic-calibrated balanced)
    lgbm = lgb.LGBMClassifier(
        n_estimators=1500, learning_rate=0.025, num_leaves=63,
        subsample=0.8, colsample_bytree=0.8, min_child_samples=40, reg_alpha=0.5, reg_lambda=2.0,
        random_state=SEED, n_jobs=-1, verbosity=-1,
    )
    lgbm.fit(X_tr, y_tr, eval_set=[(X_va, y_va)], callbacks=[lgb.early_stopping(80, verbose=False)])
    va_lgb, te_lgb = lgbm.predict_proba(X_va)[:, 1], lgbm.predict_proba(X_te)[:, 1]
    results["Brazil_v2_LightGBM"] = eval_binary(y_te, te_lgb, best_f1_threshold(y_va, va_lgb))

    pos_weight = float((y_tr == 0).sum() / max((y_tr == 1).sum(), 1))
    lgbm_bal = lgb.LGBMClassifier(
        n_estimators=1500, learning_rate=0.025, num_leaves=63, scale_pos_weight=pos_weight,
        subsample=0.8, colsample_bytree=0.8, min_child_samples=40, reg_alpha=0.5, reg_lambda=2.0,
        random_state=SEED, n_jobs=-1, verbosity=-1,
    )
    lgbm_bal.fit(X_tr, y_tr, eval_set=[(X_va, y_va)], callbacks=[lgb.early_stopping(80, verbose=False)])
    iso = IsotonicRegression(out_of_bounds="clip").fit(lgbm_bal.predict_proba(X_va)[:, 1], y_va)
    va_lgb_cal = iso.predict(lgbm_bal.predict_proba(X_va)[:, 1])
    te_lgb_cal = iso.predict(lgbm_bal.predict_proba(X_te)[:, 1])
    results["Brazil_v2_LightGBM_Balanced_Cal"] = eval_binary(y_te, te_lgb_cal, best_f1_threshold(y_va, va_lgb_cal))

    # 3. CatBoost
    cb_tr, cb_va, cb_te = X_tr.copy(), X_va.copy(), X_te.copy()
    for d in (cb_tr, cb_va, cb_te):
        d["Neighbourhood_cat"] = d["Neighbourhood_cat"].astype(str)
    cb = CatBoostClassifier(iterations=1800, learning_rate=0.03, depth=6, eval_metric="AUC", random_seed=SEED, verbose=0)
    cb.fit(cb_tr, y_tr, cat_features=["Neighbourhood_cat"], eval_set=(cb_va, y_va), early_stopping_rounds=100, verbose=False)
    va_cb, te_cb = cb.predict_proba(cb_va)[:, 1], cb.predict_proba(cb_te)[:, 1]
    results["Brazil_v2_CatBoost"] = eval_binary(y_te, te_cb, best_f1_threshold(y_va, va_cb))

    # Top feature importances from CatBoost
    fi = pd.Series(cb.get_feature_importance(), index=all_cols).sort_values(ascending=False).head(15)
    print("\n=== TOP 15 v2 FEATURES (CatBoost Importance) ===")
    print(fi.to_string())

    # Subgroup slice evaluation on CatBoost (First visit vs Returning patient)
    is_first_te = X_te["is_first_appointment"].to_numpy() == 1
    print(f"\nSlice ROC-AUC | New Patients: {roc_auc_score(y_te[is_first_te], te_cb[is_first_te]):.4f} | Returning Patients: {roc_auc_score(y_te[~is_first_te], te_cb[~is_first_te]):.4f}")

    joblib.dump(lgbm, MODELS_DIR / "noshow_v2_lgbm.pkl")
    cb.save_model(str(MODELS_DIR / "noshow_v2_catboost.cbm"))
    joblib.dump({"nb_stats": nb_stats, "global_rate": global_rate, "num_cols": num_cols, "clean_stats": clean_stats}, MODELS_DIR / "feature_artifacts_v2.pkl")
    np.savez(REPORTS_DIR / "preds_tabular_v2.npz", y_va=y_va, y_te=y_te, va_lgb=va_lgb, te_lgb=te_lgb, va_cb=va_cb, te_cb=te_cb)

    eda_reports = [eda_brazil]
    if args.include_mendeley_track:
        res_m, eda_m = run_mendeley_v2_track(args.data_dir)
        results.update(res_m)
        eda_reports.append(eda_m)
    save_eda_report(eda_reports, REPORTS_DIR / "eda_report.json")

    exp_dir = ROOT / "experiments"
    exp_dir.mkdir(parents=True, exist_ok=True)
    mlflow.set_tracking_uri(f"sqlite:///{exp_dir / 'mlflow.db'}")
    mlflow.set_experiment("no_show_prediction_v2")
    with mlflow.start_run(run_name="tabular_v2_benchmark"):
        mlflow.log_metric("cv_group_roc_auc", float(np.mean(cv_aucs)))
        for mname, m in results.items():
            for k, v in m.items():
                if isinstance(v, (int, float)):
                    mlflow.log_metric(f"{mname}_{k}", float(v))

    summary = pd.DataFrame(results).T
    summary.to_csv(REPORTS_DIR / "noshow_tabular_v2_benchmark.csv")
    print("\n=== TABULAR v2 BENCHMARK ===")
    print(summary.to_string())


if __name__ == "__main__":
    main()
