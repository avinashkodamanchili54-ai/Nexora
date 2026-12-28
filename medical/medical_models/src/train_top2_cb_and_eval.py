"""Retrain Top Model #2 (CatBoost) on Train + Val combined & evaluate Top-2 Ensemble on Test."""

from pathlib import Path
import sys
import warnings

from catboost import CatBoostRegressor
import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from features_pharma import build_rich_dataset, acc_pct, ATC_CATEGORIES

MODELS_DIR = ROOT / "models"
REPORTS_DIR = ROOT / "reports"
SEED = 42


def eval_top2_horizon(horizon: int, dl_te: pd.DataFrame):
    df, feat_cols = build_rich_dataset(horizon)
    dl_col = f"dl_tv_pred_{horizon}d"

    cb_models = {}
    rows = []

    for cat in ATC_CATEGORIES:
        sub = df[df["category"] == cat].copy()
        sub["ds_str"] = sub["ds"].dt.strftime("%Y-%m-%d")

        tr = sub[sub["split"] == "train"]
        va = sub[sub["split"] == "val"]
        tv = sub[sub["split"].isin(["train", "val"])]
        te = sub[sub["split"] == "test"].merge(
            dl_te[dl_te["category"] == cat][["ds", dl_col]],
            left_on="ds_str", right_on="ds", how="inner",
        )

        # Find validated iteration count on Val, then refit on Train+Val combined!
        cb_probe = CatBoostRegressor(iterations=1200, learning_rate=0.02, depth=3, l2_leaf_reg=10.0, random_seed=SEED, verbose=False)
        cb_probe.fit(tr[feat_cols], tr["y_target"], eval_set=(va[feat_cols], va["y_target"]), early_stopping_rounds=60)
        best_iters = max(int(cb_probe.get_best_iteration() or 120), 40)

        cb_tv = CatBoostRegressor(iterations=best_iters, learning_rate=0.02, depth=3, l2_leaf_reg=10.0, random_seed=SEED, verbose=False)
        cb_tv.fit(tv[feat_cols], tv["y_target"])
        cb_models[cat] = cb_tv

        te["pred_cb_tv"] = np.maximum(0.0, cb_tv.predict(te[feat_cols]))
        te["pred_dl_tv"] = np.maximum(0.0, te[dl_col].values)
        te["pred_top2_ens"] = 0.50 * te["pred_cb_tv"] + 0.50 * te["pred_dl_tv"]
        rows.append(te[["category", "y_target", "pred_cb_tv", "pred_dl_tv", "pred_top2_ens"]])

    res = pd.concat(rows, ignore_index=True)
    print(f"\n================ TOP-2 MODELS (TRAIN+VAL COMBINED) -> {horizon}-DAY TEST ================")
    for col, label in [
        ("pred_cb_tv", "CatBoost (Train+Val)"),
        ("pred_dl_tv", "PyTorch BiGRU (Train+Val)"),
        ("pred_top2_ens", "Top-2 Ensemble (50% CB + 50% DL)"),
    ]:
        mae = mean_absolute_error(res["y_target"], res[col])
        rmse = float(np.sqrt(mean_squared_error(res["y_target"], res[col])))
        acc = acc_pct(res["y_target"].values, res[col].values)
        print(f"  {label:34s} | MAE: {mae:6.2f} | RMSE: {rmse:6.2f} | Accuracy (100-WAPE): {acc:6.2f}%")

    cat_summary = []
    for cat in ATC_CATEGORIES:
        c = res[res["category"] == cat]
        cat_summary.append({
            "category": cat,
            "mean_actual": round(float(c["y_target"].mean()), 2),
            "CB_Acc%": acc_pct(c["y_target"].values, c["pred_cb_tv"].values),
            "DL_Acc%": acc_pct(c["y_target"].values, c["pred_dl_tv"].values),
            "Top2_Ensemble_Acc%": acc_pct(c["y_target"].values, c["pred_top2_ens"].values),
            "Top2_MAE": round(float(mean_absolute_error(c["y_target"], c["pred_top2_ens"])), 2),
        })
    cat_df = pd.DataFrame(cat_summary)
    print(f"\nPer-Category Untouched Test Results ({horizon}-Day):")
    print(cat_df.to_string(index=False))
    return cb_models, cat_df


def main():
    dl_te = pd.read_parquet(REPORTS_DIR / "dl_tv_test_preds.parquet")
    cb7, df7 = eval_top2_horizon(7, dl_te)
    cb28, df28 = eval_top2_horizon(28, dl_te)

    joblib.dump({"7d": cb7, "28d": cb28}, MODELS_DIR / "top2_catboost_trainval.joblib")
    df7.to_csv(REPORTS_DIR / "top2_trainval_7d_test_results.csv", index=False)
    df28.to_csv(REPORTS_DIR / "top2_trainval_28d_test_results.csv", index=False)


if __name__ == "__main__":
    main()
