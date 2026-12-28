"""Train calibrated LightGBM, CatBoost, and XGBoost 30-day readmission models
with strict patient-grouped splits, 5-fold StratifiedGroupKFold CV, and Track B/C checks.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, Tuple

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
import xgboost as xgb
from catboost import CatBoostClassifier
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold

from eda_and_cleaning import (
    TrainNumericCleaner,
    clean_base_cohort,
    compute_train_eda,
    load_raw_diabetes,
    save_json,
    split_patient_grouped,
)
from features_readmission import ReadmissionPreprocessor, build_clinical_features
from metrics_readmission import evaluate_predictions, evaluate_subgroups, find_optimal_f1_threshold
from mimic_track import run_india_hook_benchmark, run_mimic_baseline_benchmark


def set_deterministic(seed: int = 42) -> None:
    np.random.seed(seed)


def _calibrate_and_eval(
    name: str,
    raw_va: np.ndarray,
    y_va: np.ndarray,
    raw_te: np.ndarray,
    y_te: np.ndarray,
) -> Tuple[IsotonicRegression, np.ndarray, np.ndarray, Dict[str, Any]]:
    cal = IsotonicRegression(out_of_bounds="clip")
    cal.fit(raw_va, y_va)
    prob_va = np.clip(cal.predict(raw_va), 1e-6, 1.0 - 1e-6)
    prob_te = np.clip(cal.predict(raw_te), 1e-6, 1.0 - 1e-6)
    thr = find_optimal_f1_threshold(y_va, prob_va)
    te_metrics = evaluate_predictions(y_te, prob_te, threshold=thr)
    va_metrics = evaluate_predictions(y_va, prob_va, threshold=thr)
    return (
        cal,
        prob_va,
        prob_te,
        {
            "model": name,
            "val_auroc": va_metrics["auroc"],
            "val_auprc": va_metrics["auprc"],
            **{f"test_{k}": v for k, v in te_metrics.items()},
        },
    )


def run_5fold_patient_cv(
    df_dev: pd.DataFrame, seed: int = 42
) -> Dict[str, Any]:
    """Run 5-fold StratifiedGroupKFold (patient_nbr) LightGBM CV on Train+Val."""
    sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed)
    y_dev = df_dev["target_readmit_30d"].to_numpy()
    g_dev = df_dev["patient_nbr"].to_numpy()

    aurocs, auprcs = [], []
    for fold, (tr_i, va_i) in enumerate(sgkf.split(df_dev, y_dev, g_dev), start=1):
        tr_sub = df_dev.iloc[tr_i].reset_index(drop=True)
        va_sub = df_dev.iloc[va_i].reset_index(drop=True)

        cleaner = TrainNumericCleaner().fit(tr_sub)
        tr_feat = build_clinical_features(cleaner.transform(tr_sub))
        va_feat = build_clinical_features(cleaner.transform(va_sub))

        prep = ReadmissionPreprocessor().fit(
            tr_feat, tr_sub["target_readmit_30d"].to_numpy(), tr_sub["patient_nbr"].to_numpy()
        )
        X_tr, _ = prep.transform_for_gbdt(
            tr_feat, is_train=True, y_train=tr_sub["target_readmit_30d"].to_numpy(), groups=tr_sub["patient_nbr"].to_numpy()
        )
        X_va, _ = prep.transform_for_gbdt(va_feat, is_train=False)

        pos = max(int(y_dev[tr_i].sum()), 1)
        neg = max(int((1 - y_dev[tr_i]).sum()), 1)
        model = lgb.LGBMClassifier(
            n_estimators=900,
            learning_rate=0.03,
            num_leaves=31,
            subsample_for_bin=50000,
            colsample_bytree=0.8,
            subsample=0.8,
            min_child_samples=40,
            scale_pos_weight=neg / pos,
            random_state=seed + fold,
            n_jobs=-1,
            verbose=-1,
        )
        model.fit(
            X_tr,
            y_dev[tr_i],
            eval_set=[(X_va, y_dev[va_i])],
            callbacks=[lgb.early_stopping(50, verbose=False)],
        )
        preds = model.predict_proba(X_va)[:, 1]
        aurocs.append(float(roc_auc_score(y_dev[va_i], preds)))
        auprcs.append(float(average_precision_score(y_dev[va_i], preds)))

    return {
        "n_folds": 5,
        "auroc_mean": round(float(np.mean(aurocs)), 4),
        "auroc_std": round(float(np.std(aurocs)), 4),
        "auprc_mean": round(float(np.mean(auprcs)), 4),
        "auprc_std": round(float(np.std(auprcs)), 4),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--skip-cv", action="store_true")
    parser.add_argument("--max-rows", type=int, default=0, help="0 uses full 101,766 dataset")
    args = parser.parse_args()

    set_deterministic(args.seed)
    root = Path(__file__).resolve().parent.parent
    models_dir = root / "models"
    reports_dir = root / "reports"
    proc_dir = root / "data" / "processed"
    models_dir.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)
    proc_dir.mkdir(parents=True, exist_ok=True)

    print("[1/6] Loading and cleaning diabetic_data.csv (excluding expired/hospice discharges)...")
    raw_df = load_raw_diabetes()
    if args.max_rows and args.max_rows > 0:
        raw_df = raw_df.iloc[: args.max_rows].copy()
    clean_df, cohort_stats = clean_base_cohort(raw_df, exclude_expired_hospice=True)
    print(f"Cohort ready: {cohort_stats}")

    print("[2/6] Strict patient-grouped 70% Train / 15% Val / 15% Test split...")
    df_tr, df_va, df_te = split_patient_grouped(clean_df, seed=args.seed)
    assert set(df_tr["patient_nbr"]).isdisjoint(set(df_va["patient_nbr"]))
    assert set(df_tr["patient_nbr"]).isdisjoint(set(df_te["patient_nbr"]))
    assert set(df_va["patient_nbr"]).isdisjoint(set(df_te["patient_nbr"]))

    eda_summary = compute_train_eda(df_tr, cohort_stats)
    save_json(eda_summary, reports_dir / "eda_summary.json")

    print("[3/6] Fitting Train-only cleaner, clinical features, and Patient-Grouped OOF TE...")
    cleaner = TrainNumericCleaner().fit(df_tr)
    tr_clean = cleaner.transform(df_tr)
    va_clean = cleaner.transform(df_va)
    te_clean = cleaner.transform(df_te)

    tr_feat = build_clinical_features(tr_clean)
    va_feat = build_clinical_features(va_clean)
    te_feat = build_clinical_features(te_clean)

    y_tr = tr_feat["target_readmit_30d"].to_numpy()
    y_va = va_feat["target_readmit_30d"].to_numpy()
    y_te = te_feat["target_readmit_30d"].to_numpy()
    g_tr = tr_feat["patient_nbr"].to_numpy()

    prep = ReadmissionPreprocessor().fit(tr_feat, y_tr, g_tr)
    X_tr, cat_cols = prep.transform_for_gbdt(tr_feat, is_train=True, y_train=y_tr, groups=g_tr)
    X_va, _ = prep.transform_for_gbdt(va_feat, is_train=False)
    X_te, _ = prep.transform_for_gbdt(te_feat, is_train=False)

    # Save processed feature frames + neural tensors for train_pytorch_readmission.py
    x_tr_num, x_tr_cat, card_list = prep.transform_for_pytorch(tr_feat, is_train=True, y_train=y_tr, groups=g_tr)
    x_va_num, x_va_cat, _ = prep.transform_for_pytorch(va_feat, is_train=False)
    x_te_num, x_te_cat, _ = prep.transform_for_pytorch(te_feat, is_train=False)
    np.savez_compressed(
        proc_dir / "nn_tensors.npz",
        x_tr_num=x_tr_num,
        x_tr_cat=x_tr_cat,
        y_tr=y_tr,
        x_va_num=x_va_num,
        x_va_cat=x_va_cat,
        y_va=y_va,
        x_te_num=x_te_num,
        x_te_cat=x_te_cat,
        y_te=y_te,
        cat_cardinalities=np.asarray(card_list, dtype=np.int64),
    )
    te_feat[["age_group_eval", "gender", "race", "lace_proxy_score", "diag_1_chapter"]].to_parquet(
        proc_dir / "test_meta.parquet", index=False
    )

    pos = max(int(y_tr.sum()), 1)
    neg = max(int((1 - y_tr).sum()), 1)
    spw = neg / pos
    print(f"Train positive rate={y_tr.mean():.4f} | scale_pos_weight={spw:.2f} | Features={X_tr.shape[1]}")

    print("[4/6] Training LightGBM, CatBoost, and XGBoost + Validation Isotonic Calibration...")
    # 1. LightGBM
    lgb_model = lgb.LGBMClassifier(
        n_estimators=1500,
        learning_rate=0.025,
        num_leaves=31,
        max_depth=7,
        min_child_samples=45,
        subsample=0.8,
        subsample_freq=1,
        colsample_bytree=0.8,
        reg_alpha=1.0,
        reg_lambda=2.0,
        scale_pos_weight=spw,
        random_state=args.seed,
        n_jobs=-1,
        verbose=-1,
    )
    lgb_model.fit(
        X_tr,
        y_tr,
        eval_set=[(X_va, y_va)],
        callbacks=[lgb.early_stopping(75, verbose=False)],
    )
    lgb_raw_va = lgb_model.predict_proba(X_va)[:, 1]
    lgb_raw_te = lgb_model.predict_proba(X_te)[:, 1]

    # Feature importance export
    fi_df = pd.DataFrame(
        {"feature": X_tr.columns, "importance_gain": lgb_model.booster_.feature_importance(importance_type="gain")}
    ).sort_values("importance_gain", ascending=False)
    fi_df.to_csv(reports_dir / "feature_importance_lgb.csv", index=False)

    # 2. CatBoost
    X_tr_cb, X_va_cb, X_te_cb = X_tr.copy(), X_va.copy(), X_te.copy()
    for c in cat_cols:
        X_tr_cb[c] = X_tr_cb[c].astype(str)
        X_va_cb[c] = X_va_cb[c].astype(str)
        X_te_cb[c] = X_te_cb[c].astype(str)

    cat_model = CatBoostClassifier(
        iterations=1500,
        learning_rate=0.035,
        depth=6,
        l2_leaf_reg=5.0,
        scale_pos_weight=spw,
        eval_metric="AUC",
        random_seed=args.seed,
        verbose=200,
    )
    cat_model.fit(X_tr_cb, y_tr, cat_features=cat_cols, eval_set=(X_va_cb, y_va), early_stopping_rounds=75)
    cat_raw_va = cat_model.predict_proba(X_va_cb)[:, 1]
    cat_raw_te = cat_model.predict_proba(X_te_cb)[:, 1]

    # 3. XGBoost
    xgb_model = xgb.XGBClassifier(
        n_estimators=1500,
        learning_rate=0.025,
        max_depth=6,
        min_child_weight=10,
        subsample=0.8,
        colsample_bytree=0.8,
        reg_alpha=1.0,
        reg_lambda=2.0,
        scale_pos_weight=spw,
        enable_categorical=True,
        tree_method="hist",
        eval_metric="aucpr",
        early_stopping_rounds=75,
        random_state=args.seed,
        n_jobs=-1,
    )
    xgb_model.fit(X_tr, y_tr, eval_set=[(X_va, y_va)], verbose=False)
    xgb_raw_va = xgb_model.predict_proba(X_va)[:, 1]
    xgb_raw_te = xgb_model.predict_proba(X_te)[:, 1]

    # Calibrate each model strictly on Validation
    cal_lgb, lgb_va, lgb_te, m_lgb = _calibrate_and_eval("LightGBM", lgb_raw_va, y_va, lgb_raw_te, y_te)
    cal_cat, cat_va, cat_te, m_cat = _calibrate_and_eval("CatBoost", cat_raw_va, y_va, cat_raw_te, y_te)
    cal_xgb, xgb_va, xgb_te, m_xgb = _calibrate_and_eval("XGBoost", xgb_raw_va, y_va, xgb_raw_te, y_te)

    # Save artifacts & predictions
    joblib.dump({"cleaner": cleaner, "preprocessor": prep}, models_dir / "preprocessor.joblib")
    joblib.dump(lgb_model, models_dir / "lgb_model.joblib")
    joblib.dump(cat_model, models_dir / "cat_model.joblib")
    joblib.dump(xgb_model, models_dir / "xgb_model.joblib")
    joblib.dump({"lgb": cal_lgb, "cat": cal_cat, "xgb": cal_xgb}, models_dir / "calibrators_gbdt.joblib")

    np.savez_compressed(
        proc_dir / "preds_gbdt.npz",
        lgb_va=lgb_va,
        cat_va=cat_va,
        xgb_va=xgb_va,
        y_va=y_va,
        lgb_te=lgb_te,
        cat_te=cat_te,
        xgb_te=xgb_te,
        y_te=y_te,
    )

    results = [m_lgb, m_cat, m_xgb]
    pd.DataFrame(results).to_csv(reports_dir / "gbdt_benchmark.csv", index=False)
    print("\n--- Track A Tabular Test Results ---")
    print(pd.DataFrame(results).to_string(index=False))

    # Subgroup check for LightGBM
    sg_rows = evaluate_subgroups(te_feat, y_te, lgb_te)
    pd.DataFrame(sg_rows).to_csv(reports_dir / "subgroup_fairness_lgb.csv", index=False)

    # 5-fold patient CV
    if not args.skip_cv:
        print("[5/6] Running 5-fold StratifiedGroupKFold CV (Train+Val)...")
        df_dev = pd.concat([df_tr, df_va], ignore_index=True)
        cv_summary = run_5fold_patient_cv(df_dev, seed=args.seed)
        save_json(cv_summary, reports_dir / "cv_5fold_lgb.json")
        print(f"5-Fold Patient-Grouped CV: {cv_summary}")

    # Track B (MIMIC-IV) & Track C (India Hook)
    print("[6/6] Running Track B (MIMIC-IV) & Track C (India Kaggle Hook)...")
    track_reports = {}
    try:
        track_reports["track_b_mimic"] = run_mimic_baseline_benchmark(seed=args.seed)
    except Exception as exc:
        track_reports["track_b_mimic"] = {"status": f"error: {exc}"}
    track_reports["track_c_india"] = run_india_hook_benchmark(seed=args.seed)
    save_json(track_reports, reports_dir / "multitrack_summary.json")
    print(json.dumps(track_reports, indent=2))


if __name__ == "__main__":
    main()
