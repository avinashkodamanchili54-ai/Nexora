"""Shared Feature Builder for CatBoost & Top-2 Ensemble."""

from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
RAW_CSV = ROOT.parent / "pharmasales" / "salesdaily.csv"
ATC_CATEGORIES = ["M01AB", "M01AE", "N02BA", "N02BE", "N05B", "N05C", "R03", "R06"]


def acc_pct(y, p) -> float:
    wape = np.abs(y - p).sum() / max(float(np.sum(y)), 1e-6) * 100.0
    return round(max(0.0, 100.0 - wape), 2)


def build_rich_dataset(horizon: int) -> tuple[pd.DataFrame, list[str]]:
    raw = pd.read_csv(RAW_CSV)
    raw["ds"] = pd.to_datetime(raw["datum"], format="%m/%d/%Y", errors="raise")
    raw = raw.sort_values("ds").reset_index(drop=True)
    raw = raw[raw["Hour"] == 276].reset_index(drop=True)

    n_days = len(raw)
    train_cut = int(0.70 * n_days)
    val_cut = int(0.85 * n_days)

    total_prev = raw[ATC_CATEGORIES].sum(axis=1).astype(float).shift(1)
    n02be_prev = raw["N02BE"].astype(float).shift(1)
    r03_prev = raw["R03"].astype(float).shift(1)

    shared_ctx = pd.DataFrame({
        "all_meds_roll_7": total_prev.rolling(7).mean(),
        "all_meds_roll_28": total_prev.rolling(28).mean(),
        "all_meds_mom": total_prev.rolling(7).mean() / (total_prev.rolling(28).mean() + 1.0),
        "n02be_roll_7": n02be_prev.rolling(7).mean(),
        "r03_roll_7": r03_prev.rolling(7).mean(),
    })

    rows = []
    for cat in ATC_CATEGORIES:
        s = raw[cat].astype(float)
        prev = s.shift(1)
        df = pd.DataFrame({"ds": raw["ds"], "category": cat})

        for lag in (1, 2, 3, 7, 14, 21, 28, 56, 364):
            df[f"lag_{lag}"] = s.shift(lag)
        for w in (7, 14, 28, 56):
            df[f"roll_mean_{w}"] = prev.rolling(w).mean()
            df[f"roll_std_{w}"] = prev.rolling(w).std().fillna(0.0)
            df[f"roll_median_{w}"] = prev.rolling(w).median()
        df["ewm_7"] = prev.ewm(span=7, adjust=False).mean()
        df["ewm_28"] = prev.ewm(span=28, adjust=False).mean()
        df["mom_7_28"] = df["roll_mean_7"] / (df["roll_mean_28"] + 0.1)
        df["mom_14_56"] = df["roll_mean_14"] / (df["roll_mean_56"] + 0.1)

        y_fwd = s.rolling(horizon).sum().shift(-(horizon - 1))
        df["yoy_horizon_sum"] = y_fwd.shift(364)
        df["yoy_ratio"] = df["roll_mean_28"] / ((prev.shift(364).rolling(28).mean()) + 0.1)

        for c in shared_ctx.columns:
            df[c] = shared_ctx[c]

        dow = raw["ds"].dt.dayofweek
        doy = raw["ds"].dt.dayofyear
        df["dow"] = dow
        df["month"] = raw["ds"].dt.month
        df["dow_sin"] = np.sin(2 * np.pi * dow / 7.0)
        df["dow_cos"] = np.cos(2 * np.pi * dow / 7.0)
        for k in (1, 2, 3):
            df[f"doy_sin_{k}"] = np.sin(2 * np.pi * k * doy / 365.25)
            df[f"doy_cos_{k}"] = np.cos(2 * np.pi * k * doy / 365.25)

        df["y_target"] = y_fwd
        df["t_idx"] = np.arange(n_days)
        df["split"] = "drop"
        df.loc[df["t_idx"] + horizon <= train_cut, "split"] = "train"
        df.loc[(df["t_idx"] >= train_cut) & (df["t_idx"] + horizon <= val_cut), "split"] = "val"
        df.loc[(df["t_idx"] >= val_cut) & (df["t_idx"] + horizon <= n_days), "split"] = "test"
        rows.append(df)

    full = pd.concat(rows, ignore_index=True)
    feat_cols = [c for c in full.columns if c not in {"ds", "category", "y_target", "t_idx", "split"}]
    full = full[full["split"] != "drop"].dropna(subset=feat_cols + ["y_target"]).reset_index(drop=True)
    return full, feat_cols
