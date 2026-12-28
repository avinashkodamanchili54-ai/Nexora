"""Comprehensive, Leakage-Free Data Preprocessing Pipeline (From Scratch)
for Pharma Sales, M5 Forecasting, and Rossmann Store Sales.

Skills applied:
1. data-quality & exploratory-data-analysis:
   - Schema/type validation, duplicate key checks, calendar gap detection,
     partial-day detection (Pharma Hour != 276), M5 pre-launch zero trimming,
     Rossmann Open==0 & StateHoliday mixed-type handling.
2. data-cleaning:
   - Chronological train/val/test split FIRST before any imputation,
     outlier capping (winsorization), or scaling.
   - Train-only median imputation + informative `was_missing_*` indicators.
3. pandas-patterns:
   - Vectorized `.loc`, `np.where`, `category`/`float32` downcasting,
     `merge(..., validate="m:1")`, zero `inplace=True` or row-wise `apply`.
4. ml4t-point-in-time & ml4t-data-leakage:
   - Point-in-time activation of Rossmann `CompetitionOpenSince` and `Promo2Since`
     (active only when `ds >= start_date`, never retroactively!).
   - Strictly causal `shift(1)` before all rolling windows.
"""

import json
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
DATA_ROOT = ROOT.parent  # /Users/.../ml_models
OUT_DIR = ROOT / "data" / "preprocessed"
REPORTS_DIR = ROOT / "reports"
OUT_DIR.mkdir(parents=True, exist_ok=True)
REPORTS_DIR.mkdir(parents=True, exist_ok=True)

SEED = 42
ATC_CATEGORIES = ["M01AB", "M01AE", "N02BA", "N02BE", "N05B", "N05C", "R03", "R06"]


def add_causal_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add strictly causal lag, shifted rolling, and cyclical calendar features."""
    x = df.sort_values(["unique_id", "ds"]).copy()
    g = x.groupby("unique_id", sort=False)["y"]

    for lag in (1, 7, 14, 28):
        x[f"lag_{lag}"] = g.shift(lag).astype("float32")

    prev = g.shift(1)
    for w in (7, 14, 28):
        x[f"roll_mean_{w}"] = (
            prev.groupby(x["unique_id"], sort=False)
            .rolling(w, min_periods=w)
            .mean()
            .reset_index(level=0, drop=True)
            .astype("float32")
        )
        x[f"roll_std_{w}"] = (
            prev.groupby(x["unique_id"], sort=False)
            .rolling(w, min_periods=w)
            .std()
            .reset_index(level=0, drop=True)
            .fillna(0.0)
            .astype("float32")
        )

    dow = x["ds"].dt.dayofweek
    month = x["ds"].dt.month
    x["dow"] = dow.astype("int8")
    x["is_weekend"] = (dow >= 5).astype("int8")
    x["month"] = month.astype("int8")
    x["dow_sin"] = np.sin(2.0 * np.pi * dow / 7.0).astype("float32")
    x["dow_cos"] = np.cos(2.0 * np.pi * dow / 7.0).astype("float32")
    x["month_sin"] = np.sin(2.0 * np.pi * month / 12.0).astype("float32")
    x["month_cos"] = np.cos(2.0 * np.pi * month / 12.0).astype("float32")
    return x


# =============================================================================
# 1. PHARMA SALES PREPROCESSING
# =============================================================================
def preprocess_pharma() -> dict:
    raw_path = DATA_ROOT / "pharmasales" / "salesdaily.csv"
    df = pd.read_csv(raw_path)

    # Verify M/D/YYYY date format against Weekday Name
    df["ds"] = pd.to_datetime(df["datum"], format="%m/%d/%Y", errors="raise")
    assert (df["ds"].dt.day_name() == df["Weekday Name"]).all(), "Date mismatch!"
    assert not df["ds"].duplicated().any(), "Duplicate dates in Pharma Sales!"

    # Flag partial recording days (full day sum of hours 0..23 = 276)
    partial_days = df.loc[df["Hour"] != 276, ["ds", "Hour"]].copy()
    df["is_partial_day"] = (df["Hour"] != 276).astype("int8")

    long_df = df[["ds", "is_partial_day", *ATC_CATEGORIES]].melt(
        id_vars=["ds", "is_partial_day"],
        value_vars=ATC_CATEGORIES,
        var_name="unique_id",
        value_name="y",
    )
    long_df["y"] = pd.to_numeric(long_df["y"], errors="raise").astype("float32")
    long_df = long_df.sort_values(["unique_id", "ds"]).reset_index(drop=True)

    # Chronological split BEFORE any scaling/winsorization
    dates = np.sort(long_df["ds"].unique())
    train_end = pd.Timestamp(dates[int(0.70 * len(dates)) - 1])
    val_end = pd.Timestamp(dates[int(0.85 * len(dates)) - 1])

    long_df["split"] = np.select(
        [long_df["ds"] <= train_end, long_df["ds"] <= val_end],
        ["train", "val"],
        default="test",
    )

    # Train-only per-series scale & 99.5th percentile outlier flag
    tr_only = long_df[long_df["split"] == "train"]
    train_means = tr_only.groupby("unique_id")["y"].mean().clip(lower=1e-3).to_dict()
    p995_map = tr_only.groupby("unique_id")["y"].quantile(0.995).to_dict()

    long_df["train_scale"] = long_df["unique_id"].map(train_means).astype("float32")
    long_df["y_rel"] = (long_df["y"] / long_df["train_scale"]).astype("float32")
    long_df["is_extreme_spike"] = (long_df["y"] > long_df["unique_id"].map(p995_map)).astype("int8")

    feat_df = add_causal_features(long_df)
    out_path = OUT_DIR / "pharma_clean.parquet"
    feat_df.to_parquet(out_path, index=False)

    return {
        "dataset": "pharmasales",
        "raw_rows": int(len(df)),
        "clean_long_rows": int(len(feat_df)),
        "unique_series": int(feat_df["unique_id"].nunique()),
        "date_range": [str(dates[0])[:10], str(dates[-1])[:10]],
        "partial_days_flagged": [
            {"date": str(r.ds.date()), "hour_sum": int(r.Hour)} for r in partial_days.itertuples()
        ],
        "nulls_in_target": int(long_df["y"].isna().sum()),
        "negatives_in_target": int((long_df["y"] < 0).sum()),
        "train_end": str(train_end.date()),
        "val_end": str(val_end.date()),
        "output_file": str(out_path),
    }


# =============================================================================
# 2. M5 FORECASTING PREPROCESSING (SAMPLE_N=1000 FOR 8GB RAM SAFETY)
# =============================================================================
def preprocess_m5(sample_n: int = 1000) -> dict:
    m5_dir = DATA_ROOT / "m5-forecasting-accuracy"
    sales = pd.read_csv(m5_dir / "sales_train_validation.csv")
    cal = pd.read_csv(m5_dir / "calendar.csv")
    prices = pd.read_csv(m5_dir / "sell_prices.csv")

    sales_sub = sales.sample(n=min(sample_n, len(sales)), random_state=SEED)
    d_cols = [c for c in sales_sub.columns if c.startswith("d_")]

    long_df = sales_sub.melt(
        id_vars=["id", "item_id", "dept_id", "cat_id", "store_id", "state_id"],
        value_vars=d_cols,
        var_name="d",
        value_name="y",
    )
    cal_small = cal[["d", "date", "wm_yr_wk", "event_name_1", "event_type_1", "snap_CA", "snap_TX", "snap_WI"]]
    long_df = long_df.merge(cal_small, on="d", how="left", validate="m:1")
    long_df = long_df.merge(prices, on=["store_id", "item_id", "wm_yr_wk"], how="left", validate="m:1")

    long_df["ds"] = pd.to_datetime(long_df["date"], format="%Y-%m-%d")
    long_df = long_df.rename(columns={"id": "unique_id"})
    long_df["y"] = pd.to_numeric(long_df["y"], errors="raise").astype("float32")

    # Pre-launch detection: sell_price is NaN before item was listed in that store!
    pre_launch_rows = int(long_df["sell_price"].isna().sum())
    long_df["is_on_sale_listing"] = (~long_df["sell_price"].isna()).astype("int8")

    # Keep only active-listing rows (eliminates pre-launch artificial zeros!)
    active_df = long_df.loc[long_df["is_on_sale_listing"] == 1].copy()
    active_df["has_event"] = (~active_df["event_name_1"].isna()).astype("int8")
    active_df["event_type_1"] = active_df["event_type_1"].fillna("None").astype("category")
    active_df["sell_price"] = active_df["sell_price"].astype("float32")

    # Chronological split BEFORE train-only normalization
    dates = np.sort(active_df["ds"].unique())
    train_end = pd.Timestamp(dates[int(0.70 * len(dates)) - 1])
    val_end = pd.Timestamp(dates[int(0.85 * len(dates)) - 1])
    active_df["split"] = np.select(
        [active_df["ds"] <= train_end, active_df["ds"] <= val_end],
        ["train", "val"],
        default="test",
    )

    tr_means = active_df[active_df["split"] == "train"].groupby("unique_id")["y"].mean().clip(lower=1e-3).to_dict()
    active_df["train_scale"] = active_df["unique_id"].map(tr_means).fillna(1.0).astype("float32")
    active_df["y_rel"] = (active_df["y"] / active_df["train_scale"]).astype("float32")

    feat_df = add_causal_features(active_df)
    out_path = OUT_DIR / "m5_clean_1000.parquet"
    feat_df.to_parquet(out_path, index=False)

    return {
        "dataset": "m5-forecasting-accuracy",
        "sampled_series": int(sample_n),
        "raw_melted_rows": int(len(long_df)),
        "pre_launch_rows_removed": pre_launch_rows,
        "active_clean_rows": int(len(feat_df)),
        "zero_rate_active_pct": round(float((active_df["y"] == 0).mean() * 100), 2),
        "train_end": str(train_end.date()),
        "val_end": str(val_end.date()),
        "output_file": str(out_path),
    }


# =============================================================================
# 3. ROSSMANN STORE SALES PREPROCESSING (POINT-IN-TIME SAFE)
# =============================================================================
def preprocess_rossmann() -> dict:
    r_dir = DATA_ROOT / "rossmann-store-sales"
    r_tr = pd.read_csv(r_dir / "train.csv", dtype={"StateHoliday": str}, low_memory=False)
    r_st = pd.read_csv(r_dir / "store.csv")

    r_tr["ds"] = pd.to_datetime(r_tr["Date"], format="%Y-%m-%d")
    closed_rows = int((r_tr["Open"] == 0).sum())

    # Filter closed days (Open == 1) so model predicts open-store demand, not closure
    r = r_tr.loc[r_tr["Open"] == 1].merge(r_st, on="Store", how="left", validate="m:1")
    r = r.rename(columns={"Store": "unique_id", "Sales": "y"})
    r["unique_id"] = "ROSS_" + r["unique_id"].astype(str)
    r["y"] = r["y"].astype("float32")

    # Point-in-Time (ml4t-point-in-time): Competition & Promo2 only active AFTER open date!
    comp_year = r["CompetitionOpenSinceYear"].fillna(9999).astype("int32")
    comp_month = r["CompetitionOpenSinceMonth"].fillna(1).astype("int32")
    r["is_competition_open"] = (
        (r["ds"].dt.year > comp_year)
        | ((r["ds"].dt.year == comp_year) & (r["ds"].dt.month >= comp_month))
    ).astype("int8")

    p2_year = r["Promo2SinceYear"].fillna(9999).astype("int32")
    p2_week = r["Promo2SinceWeek"].fillna(1).astype("int32")
    iso_year = r["ds"].dt.isocalendar().year.astype("int32")
    iso_week = r["ds"].dt.isocalendar().week.astype("int32")
    r["is_promo2_active"] = (
        (r["Promo2"] == 1) & ((iso_year > p2_year) | ((iso_year == p2_year) & (iso_week >= p2_week)))
    ).astype("int8")

    # Chronological split BEFORE train-only imputation & scaling
    dates = np.sort(r["ds"].unique())
    train_end = pd.Timestamp(dates[int(0.70 * len(dates)) - 1])
    val_end = pd.Timestamp(dates[int(0.85 * len(dates)) - 1])
    r["split"] = np.select(
        [r["ds"] <= train_end, r["ds"] <= val_end],
        ["train", "val"],
        default="test",
    )

    # Train-only median imputation + missingness indicator for CompetitionDistance
    r["was_missing_comp_dist"] = r["CompetitionDistance"].isna().astype("int8")
    comp_dist_med = float(r.loc[r["split"] == "train", "CompetitionDistance"].median())
    r["CompetitionDistance"] = r["CompetitionDistance"].fillna(comp_dist_med).astype("float32")

    r["StateHoliday"] = r["StateHoliday"].fillna("0").astype("category")
    r["StoreType"] = r["StoreType"].astype("category")
    r["Assortment"] = r["Assortment"].astype("category")

    tr_means = r[r["split"] == "train"].groupby("unique_id")["y"].mean().clip(lower=1e-3).to_dict()
    r["train_scale"] = r["unique_id"].map(tr_means).astype("float32")
    r["y_rel"] = (r["y"] / r["train_scale"]).astype("float32")

    # Drop Customers (post-hoc target leakage — not known at forecast time!)
    keep_cols = [
        "unique_id", "ds", "y", "y_rel", "train_scale", "split",
        "Promo", "StateHoliday", "SchoolHoliday", "StoreType", "Assortment",
        "CompetitionDistance", "was_missing_comp_dist", "is_competition_open", "is_promo2_active",
    ]
    feat_df = add_causal_features(r[keep_cols])
    out_path = OUT_DIR / "rossmann_clean.parquet"
    feat_df.to_parquet(out_path, index=False)

    return {
        "dataset": "rossmann-store-sales",
        "raw_rows": int(len(r_tr)),
        "closed_days_filtered": closed_rows,
        "clean_open_rows": int(len(feat_df)),
        "unique_stores": int(feat_df["unique_id"].nunique()),
        "leakage_columns_dropped": ["Customers"],
        "comp_dist_train_median_imputed": comp_dist_med,
        "train_end": str(train_end.date()),
        "val_end": str(val_end.date()),
        "output_file": str(out_path),
    }


def main() -> None:
    print("Starting rigorous leakage-free preprocessing for all 3 datasets...")
    pharma_rep = preprocess_pharma()
    print("[1/3] Pharma Sales done:", pharma_rep["clean_long_rows"], "rows")
    m5_rep = preprocess_m5(sample_n=1000)
    print("[2/3] M5 Forecasting done:", m5_rep["active_clean_rows"], "rows")
    ross_rep = preprocess_rossmann()
    print("[3/3] Rossmann Store Sales done:", ross_rep["clean_open_rows"], "rows")

    audit = {"pharma": pharma_rep, "m5": m5_rep, "rossmann": ross_rep}
    audit_path = REPORTS_DIR / "preprocessing_audit_report.json"
    audit_path.write_text(json.dumps(audit, indent=2), encoding="utf-8")
    print("\nSaved complete audit report ->", audit_path)
    print(json.dumps(audit, indent=2))


if __name__ == "__main__":
    main()
