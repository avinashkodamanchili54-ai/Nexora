"""Top-Most Indian Medical Demand Forecasting Benchmark — Tabular Models (Naive, LightGBM, CatBoost).

Integrates:
- Dataset 1: Indian pharmacy demand & stockout forecasting (dispensing + context + drugs + stores)
- Dataset 2: Indian pharmacy sales & payments 2025-26 (inventory_snapshot + medicine_master)
  evaluated at both Category-level (12 therapeutic classes) and SKU-level (163 SKUs)
- Dataset 3: Indian-Medicine-Dataset-main (253,973 Indian SKUs -> salt competition & INR price stats)

Zero data leakage:
- Strict chronological 70% Train / 15% Val / 15% Test split.
- All lags/rolling stats use .shift(1); all target encodings/scales fit strictly on Train.
- Saves Val & Test predictions to `reports/indian_preds_*.npz` for pure-PyTorch ensemble blending.
"""

from pathlib import Path
import sys
import warnings
import joblib
import numpy as np
import pandas as pd
import lightgbm as lgb
from catboost import CatBoostRegressor

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parent.parent
INDIAN_DIR = ROOT.parent / "indian_pharma"
MODELS_DIR = ROOT / "models"
REPORTS_DIR = ROOT / "reports"
sys.path.insert(0, str(ROOT / "src"))

from indian_catalog_d3 import enrich_drug_names_with_d3

SEED = 42


def metrics(y_true, y_pred) -> dict:
    y = np.asarray(y_true, dtype=float)
    p = np.maximum(0.0, np.asarray(y_pred, dtype=float))
    mae = float(np.mean(np.abs(y - p)))
    rmse = float(np.sqrt(np.mean((y - p) ** 2)))
    wape = float(np.sum(np.abs(y - p)) / max(np.sum(np.abs(y)), 1e-6) * 100.0)
    bias = float((np.sum(p) - np.sum(y)) / max(np.sum(y), 1e-6) * 100.0)
    return {
        "MAE": round(mae, 2),
        "RMSE": round(rmse, 2),
        "WAPE": round(wape, 2),
        "Accuracy": round(max(0.0, 100.0 - wape), 2),
        "Bias_Pct": round(bias, 2),
    }


def add_group_lag_features(df: pd.DataFrame, group_col: str, target_col: str, lags=(1, 2, 3, 4, 8, 12)) -> pd.DataFrame:
    df = df.sort_values([group_col, "ds"]).reset_index(drop=True)
    g = df.groupby(group_col, sort=False)[target_col]
    for l in lags:
        df[f"lag_{l}"] = g.shift(l)
    shifted = g.shift(1)
    df["roll_mean_4"] = shifted.groupby(df[group_col], sort=False).transform(lambda s: s.rolling(4, min_periods=1).mean())
    df["roll_mean_8"] = shifted.groupby(df[group_col], sort=False).transform(lambda s: s.rolling(8, min_periods=1).mean())
    df["roll_mean_12"] = shifted.groupby(df[group_col], sort=False).transform(lambda s: s.rolling(12, min_periods=1).mean())
    df["roll_std_4"] = shifted.groupby(df[group_col], sort=False).transform(lambda s: s.rolling(4, min_periods=1).std()).fillna(0.0)
    df["ewm_4"] = shifted.groupby(df[group_col], sort=False).transform(lambda s: s.ewm(span=4, adjust=False).mean())
    df["diff_1_4"] = df["lag_1"] - df["roll_mean_4"]
    df["week_of_year"] = df["ds"].dt.isocalendar().week.astype(int)
    df["month"] = df["ds"].dt.month.astype(int)
    df["sin_woy"] = np.sin(2 * np.pi * df["week_of_year"] / 52.0)
    df["cos_woy"] = np.cos(2 * np.pi * df["week_of_year"] / 52.0)
    return df


def run_dataset_1(salt_stats: pd.DataFrame, prim_stats: pd.DataFrame):
    d1_dir = INDIAN_DIR / "Indian pharmacy demand and stockout forecasting"
    disp = pd.read_csv(d1_dir / "dispensing.csv")
    ctx = pd.read_csv(d1_dir / "context.csv")
    drugs = pd.read_csv(d1_dir / "drugs.csv")
    stores = pd.read_csv(d1_dir / "stores.csv")

    d3_d1 = enrich_drug_names_with_d3(drugs["name"].tolist(), salt_stats, prim_stats).drop_duplicates(subset=["raw_name"])
    drugs = drugs.merge(d3_d1, left_on="name", right_on="raw_name", how="left").drop(columns=["raw_name"])

    disp["ds"] = pd.to_datetime(disp["date"])
    ctx["ds"] = pd.to_datetime(ctx["date"])

    ctx_cols = [
        "region", "ds", "rainfall_anomaly", "monsoon_phase", "festival_intensity",
        "sev_dengue", "sev_malaria", "sev_flu", "sev_diarrhoeal",
        "sev_respiratory", "sev_typhoid", "sev_chikungunya", "sev_leptospirosis",
    ]
    df = disp.merge(ctx[ctx_cols], on=["region", "ds"], how="left", validate="m:1")
    df = df.merge(drugs[["drug_id", "category", "shelf_life_weeks", "seasonal_amplitude", "responds_to", "d3_matched", "d3_brand_count", "d3_median_price_inr"]], on="drug_id", how="left")
    df = df.merge(stores[["store_id", "catchment_population", "supplier_lead_time_weeks"]], on="store_id", how="left")
    df["unique_id"] = df["store_id"] + "_" + df["drug_id"]

    df = add_group_lag_features(df, "unique_id", "demand", lags=(1, 2, 3, 4, 8, 12, 26))

    # Chronological 70 / 15 / 15 split
    dates = np.sort(df["ds"].unique())
    tr_end = pd.Timestamp(dates[int(0.70 * len(dates)) - 1])
    va_end = pd.Timestamp(dates[int(0.85 * len(dates)) - 1])

    df_model = df.dropna(subset=["lag_26"]).copy()

    # Train-only series mean/std target encoding (leak-free!)
    tr_stats = (
        df_model[df_model["ds"] <= tr_end]
        .groupby("unique_id")["demand"]
        .agg(uid_tr_mean="mean", uid_tr_std="std")
        .fillna(0.0)
        .reset_index()
    )
    df_model = df_model.merge(tr_stats, on="unique_id", how="left")
    df_model["d3_median_price_inr"] = df_model["d3_median_price_inr"].fillna(df_model["unit_price_inr"])

    cat_cols = ["store_id", "drug_id", "region", "category", "monsoon_phase", "responds_to"]
    for c in cat_cols:
        df_model[c] = df_model[c].astype(str).astype("category")

    feature_cols = [
        "lag_1", "lag_2", "lag_3", "lag_4", "lag_8", "lag_12", "lag_26",
        "roll_mean_4", "roll_mean_8", "roll_mean_12", "roll_std_4", "ewm_4", "diff_1_4",
        "uid_tr_mean", "uid_tr_std",
        "week_of_year", "month", "sin_woy", "cos_woy",
        "rainfall_anomaly", "festival_intensity",
        "sev_dengue", "sev_malaria", "sev_flu", "sev_diarrhoeal",
        "sev_respiratory", "sev_typhoid", "sev_chikungunya", "sev_leptospirosis",
        "shelf_life_weeks", "seasonal_amplitude", "catchment_population", "supplier_lead_time_weeks",
        "unit_price_inr", "d3_matched", "d3_brand_count", "d3_median_price_inr",
    ] + cat_cols

    tr = df_model[df_model["ds"] <= tr_end]
    va = df_model[(df_model["ds"] > tr_end) & (df_model["ds"] <= va_end)]
    te = df_model[df_model["ds"] > va_end]

    X_tr, y_tr = tr[feature_cols], tr["demand"].to_numpy()
    X_va, y_va = va[feature_cols], va["demand"].to_numpy()
    X_te, y_te = te[feature_cols], te["demand"].to_numpy()

    # 1. Naive
    res_naive = metrics(y_te, te["lag_1"].to_numpy())

    # 2. LightGBM
    lgbm = lgb.LGBMRegressor(
        objective="regression_l1", n_estimators=2000, learning_rate=0.03,
        num_leaves=63, subsample=0.8, colsample_bytree=0.8, reg_alpha=0.5, reg_lambda=2.0,
        random_state=SEED, n_jobs=-1, verbosity=-1,
    )
    lgbm.fit(X_tr, y_tr, eval_set=[(X_va, y_va)], callbacks=[lgb.early_stopping(80, verbose=False)])
    va_lgb = np.maximum(0.0, lgbm.predict(X_va))
    te_lgb = np.maximum(0.0, lgbm.predict(X_te))
    res_lgb = metrics(y_te, te_lgb)

    # 3. CatBoost
    cb_X_tr, cb_X_va, cb_X_te = X_tr.copy(), X_va.copy(), X_te.copy()
    for c in cat_cols:
        cb_X_tr[c] = cb_X_tr[c].astype(str)
        cb_X_va[c] = cb_X_va[c].astype(str)
        cb_X_te[c] = cb_X_te[c].astype(str)

    cb = CatBoostRegressor(
        iterations=2500, learning_rate=0.04, depth=7, loss_function="MAE",
        random_seed=SEED, verbose=0,
    )
    cb.fit(cb_X_tr, y_tr, cat_features=cat_cols, eval_set=(cb_X_va, y_va), early_stopping_rounds=100, verbose=False)
    va_cb = np.maximum(0.0, cb.predict(cb_X_va))
    te_cb = np.maximum(0.0, cb.predict(cb_X_te))
    res_cb = metrics(y_te, te_cb)

    joblib.dump(lgbm, MODELS_DIR / "indian_d1_lgbm.pkl")
    cb.save_model(str(MODELS_DIR / "indian_d1_catboost.cbm"))
    np.savez(REPORTS_DIR / "indian_preds_d1.npz", y_va=y_va, y_te=y_te, va_lgb=va_lgb, te_lgb=te_lgb, va_cb=va_cb, te_cb=te_cb)

    print("\n=== INDIAN DATASET 1 (47,424 rows, 304 Store x Drug, 156 wks, D1+D3 Enriched) ===")
    print(f"  Naive (Last Week) : {res_naive}")
    print(f"  LightGBM (L1)     : {res_lgb}")
    print(f"  CatBoost (MAE)    : {res_cb}")
    return {"D1_Naive": res_naive, "D1_LightGBM": res_lgb, "D1_CatBoost": res_cb}


def run_dataset_2(salt_stats: pd.DataFrame, prim_stats: pd.DataFrame):
    d2_dir = INDIAN_DIR / "indian pharmacy sales and payments 2025-26"
    inv = pd.read_csv(d2_dir / "inventory_snapshot.csv")
    mm = pd.read_csv(d2_dir / "medicine_master.csv")

    d3_d2 = enrich_drug_names_with_d3(mm["Generic_Name"].tolist(), salt_stats, prim_stats).drop_duplicates(subset=["raw_name"])
    mm = mm.merge(d3_d2, left_on="Generic_Name", right_on="raw_name", how="left").drop(columns=["raw_name"])

    inv["ds"] = pd.to_datetime(inv["Snapshot_Date"], format="%d-%m-%Y")
    inv = inv.merge(
        mm[["Medicine_ID", "Medicine_Category", "Prescription_Required", "Standard_Selling_Price_INR", "Shelf_Life_Months", "Reorder_Level", "d3_matched", "d3_brand_count", "d3_median_price_inr"]],
        on="Medicine_ID", how="left", suffixes=("", "_mm"),
    )

    # --- TRACK 2A: Category-Level Weekly Aggregation (12 Therapeutic Classes x 53 weeks) ---
    cat_df = (
        inv.groupby(["Medicine_Category", "ds"], as_index=False)
        .agg(
            Units_Sold=("Units_Sold", "sum"),
            Opening_Stock=("Opening_Stock", "sum"),
            Expiring_Flag=("Expiring_Within_90_Days_Flag", "mean"),
            Avg_Price=("Standard_Selling_Price_INR", "mean"),
            D3_Brands=("d3_brand_count", "mean"),
        )
    )
    cat_df = add_group_lag_features(cat_df, "Medicine_Category", "Units_Sold", lags=(1, 2, 3, 4, 8))
    dates = np.sort(cat_df["ds"].unique())
    tr_end = pd.Timestamp(dates[int(0.70 * len(dates)) - 1])
    va_end = pd.Timestamp(dates[int(0.85 * len(dates)) - 1])

    cat_m = cat_df.dropna(subset=["lag_8"]).copy()
    tr_st = cat_m[cat_m["ds"] <= tr_end].groupby("Medicine_Category")["Units_Sold"].agg(cat_tr_mean="mean", cat_tr_std="std").fillna(0.0).reset_index()
    cat_m = cat_m.merge(tr_st, on="Medicine_Category", how="left")
    cat_m["Medicine_Category"] = cat_m["Medicine_Category"].astype(str).astype("category")

    fcols_cat = ["lag_1", "lag_2", "lag_3", "lag_4", "lag_8", "roll_mean_4", "roll_mean_8", "roll_std_4", "ewm_4", "diff_1_4", "cat_tr_mean", "cat_tr_std", "week_of_year", "month", "sin_woy", "cos_woy", "Avg_Price", "D3_Brands", "Medicine_Category"]
    tr, va, te = cat_m[cat_m["ds"] <= tr_end], cat_m[(cat_m["ds"] > tr_end) & (cat_m["ds"] <= va_end)], cat_m[cat_m["ds"] > va_end]

    res_cat_naive = metrics(te["Units_Sold"], te["lag_1"])

    lgb_cat = lgb.LGBMRegressor(objective="regression_l1", n_estimators=1000, learning_rate=0.03, num_leaves=15, min_child_samples=5, random_state=SEED, verbosity=-1)
    lgb_cat.fit(tr[fcols_cat], tr["Units_Sold"], eval_set=[(va[fcols_cat], va["Units_Sold"])], callbacks=[lgb.early_stopping(60, verbose=False)])
    va_lgb_c = np.maximum(0.0, lgb_cat.predict(va[fcols_cat]))
    te_lgb_c = np.maximum(0.0, lgb_cat.predict(te[fcols_cat]))
    res_cat_lgb = metrics(te["Units_Sold"], te_lgb_c)

    cb_tr, cb_va, cb_te = tr[fcols_cat].copy(), va[fcols_cat].copy(), te[fcols_cat].copy()
    for d in (cb_tr, cb_va, cb_te):
        d["Medicine_Category"] = d["Medicine_Category"].astype(str)
    cb_cat = CatBoostRegressor(iterations=1500, learning_rate=0.03, depth=5, loss_function="MAE", random_seed=SEED, verbose=0)
    cb_cat.fit(cb_tr, tr["Units_Sold"], cat_features=["Medicine_Category"], eval_set=(cb_va, va["Units_Sold"]), early_stopping_rounds=80, verbose=False)
    va_cb_c = np.maximum(0.0, cb_cat.predict(cb_va))
    te_cb_c = np.maximum(0.0, cb_cat.predict(cb_te))
    res_cat_cb = metrics(te["Units_Sold"], te_cb_c)

    np.savez(REPORTS_DIR / "indian_preds_d2_cat.npz", y_va=va["Units_Sold"].to_numpy(), y_te=te["Units_Sold"].to_numpy(), va_lgb=va_lgb_c, te_lgb=te_lgb_c, va_cb=va_cb_c, te_cb=te_cb_c)

    print("\n=== INDIAN DATASET 2A: Category-Level (12 Categories x 53 wks) ===")
    print(f"  Naive (Last Week) : {res_cat_naive}")
    print(f"  LightGBM (L1)     : {res_cat_lgb}")
    print(f"  CatBoost (MAE)    : {res_cat_cb}")

    # --- TRACK 2B: SKU-Level Weekly (163 SKUs x 53 weeks) ---
    sku_df = add_group_lag_features(inv, "Medicine_ID", "Units_Sold", lags=(1, 2, 3, 4, 8))
    sku_m = sku_df.dropna(subset=["lag_8"]).copy()
    tr_s = sku_m[sku_m["ds"] <= tr_end].groupby("Medicine_ID")["Units_Sold"].agg(sku_tr_mean="mean", sku_tr_std="std").fillna(0.0).reset_index()
    sku_m = sku_m.merge(tr_s, on="Medicine_ID", how="left")
    sku_m["d3_median_price_inr"] = sku_m["d3_median_price_inr"].fillna(sku_m["Standard_Selling_Price_INR"])
    sku_m["Prescription_Required"] = sku_m["Prescription_Required"].astype(str).str.lower().isin(["yes", "true", "1"]).astype(int)
    sku_cats = ["Medicine_ID", "Medicine_Category"]
    for c in sku_cats:
        sku_m[c] = sku_m[c].astype(str).astype("category")

    fcols_sku = [
        "lag_1", "lag_2", "lag_3", "lag_4", "lag_8", "roll_mean_4", "roll_mean_8", "roll_std_4", "ewm_4", "diff_1_4",
        "sku_tr_mean", "sku_tr_std", "week_of_year", "month", "sin_woy", "cos_woy",
        "Opening_Stock", "Reorder_Level", "Expiring_Within_90_Days_Flag",
        "Prescription_Required", "Standard_Selling_Price_INR", "Shelf_Life_Months",
        "d3_matched", "d3_brand_count", "d3_median_price_inr",
    ] + sku_cats

    tr, va, te = sku_m[sku_m["ds"] <= tr_end], sku_m[(sku_m["ds"] > tr_end) & (sku_m["ds"] <= va_end)], sku_m[sku_m["ds"] > va_end]
    res_sku_naive = metrics(te["Units_Sold"], te["lag_1"])

    lgb_sku = lgb.LGBMRegressor(objective="tweedie", tweedie_variance_power=1.2, n_estimators=1200, learning_rate=0.03, num_leaves=31, random_state=SEED, verbosity=-1)
    lgb_sku.fit(tr[fcols_sku], tr["Units_Sold"], eval_set=[(va[fcols_sku], va["Units_Sold"])], callbacks=[lgb.early_stopping(60, verbose=False)])
    va_lgb_s = np.maximum(0.0, lgb_sku.predict(va[fcols_sku]))
    te_lgb_s = np.maximum(0.0, lgb_sku.predict(te[fcols_sku]))
    res_sku_lgb = metrics(te["Units_Sold"], te_lgb_s)

    cb_tr, cb_va, cb_te = tr[fcols_sku].copy(), va[fcols_sku].copy(), te[fcols_sku].copy()
    for d in (cb_tr, cb_va, cb_te):
        for c in sku_cats:
            d[c] = d[c].astype(str)
    cb_sku = CatBoostRegressor(iterations=1500, learning_rate=0.03, depth=6, loss_function="RMSE", random_seed=SEED, verbose=0)
    cb_sku.fit(cb_tr, tr["Units_Sold"], cat_features=sku_cats, eval_set=(cb_va, va["Units_Sold"]), early_stopping_rounds=80, verbose=False)
    va_cb_s = np.maximum(0.0, cb_sku.predict(cb_va))
    te_cb_s = np.maximum(0.0, cb_sku.predict(cb_te))
    res_sku_cb = metrics(te["Units_Sold"], te_cb_s)

    np.savez(REPORTS_DIR / "indian_preds_d2_sku.npz", y_va=va["Units_Sold"].to_numpy(), y_te=te["Units_Sold"].to_numpy(), va_lgb=va_lgb_s, te_lgb=te_lgb_s, va_cb=va_cb_s, te_cb=te_cb_s)

    print("\n=== INDIAN DATASET 2B: SKU-Level (163 SKUs x 53 wks, D2+D3 Enriched) ===")
    print(f"  Naive (Last Week) : {res_sku_naive}")
    print(f"  LightGBM (Tweedie): {res_sku_lgb}")
    print(f"  CatBoost (RMSE)   : {res_sku_cb}")
    return {
        "D2_Cat_Naive": res_cat_naive, "D2_Cat_LightGBM": res_cat_lgb, "D2_Cat_CatBoost": res_cat_cb,
        "D2_SKU_Naive": res_sku_naive, "D2_SKU_LightGBM": res_sku_lgb, "D2_SKU_CatBoost": res_sku_cb,
    }


if __name__ == "__main__":
    salt_stats = pd.read_csv(MODELS_DIR / "indian_d3_salt_stats.csv")
    prim_stats = pd.read_csv(MODELS_DIR / "indian_d3_primary_salt_stats.csv")
    r1 = run_dataset_1(salt_stats, prim_stats)
    r2 = run_dataset_2(salt_stats, prim_stats)
    summary = pd.DataFrame({**r1, **r2}).T
    summary.to_csv(REPORTS_DIR / "indian_tabular_benchmark.csv")
    print("\nSaved tabular benchmark to reports/indian_tabular_benchmark.csv")
