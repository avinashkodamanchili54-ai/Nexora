"""Train-Only Exploratory Data Analysis (EDA) & Leakage-Safe Data Cleaning.

Follows /exploratory-data-analysis and /data-cleaning skills:
- Profiles shape, dtypes, memory, missingness, class imbalance, outliers, and leakage suspects
  strictly on the training split.
- Fits winsorization bounds (1st/99th percentiles) and median imputers strictly on Train.
"""

import json
from pathlib import Path
import numpy as np
import pandas as pd


def run_train_only_eda(train_df: pd.DataFrame, target_col: str = "target", name: str = "Brazil") -> dict:
    num_df = train_df.select_dtypes(include=[np.number])
    miss = train_df.isna().mean()
    miss_cols = {k: round(float(v), 4) for k, v in miss[miss > 0].items()}

    corr_target = {}
    leakage_suspects = []
    if target_col in num_df.columns:
        c = num_df.corr()[target_col].drop(labels=[target_col], errors="ignore").dropna()
        corr_target = {k: round(float(v), 4) for k, v in c.abs().sort_values(ascending=False).head(10).items()}
        leakage_suspects = [k for k, v in c.abs().items() if v > 0.95]

    pos_rate = float(train_df[target_col].mean()) if target_col in train_df.columns else 0.0
    report = {
        "dataset": name,
        "train_rows": int(len(train_df)),
        "columns": int(train_df.shape[1]),
        "memory_mb": round(float(train_df.memory_usage(deep=True).sum() / 1e6), 2),
        "positive_rate": round(pos_rate, 4),
        "imbalance_ratio_neg_to_pos": round((1.0 - pos_rate) / max(pos_rate, 1e-6), 2),
        "missing_columns": miss_cols,
        "duplicate_rows": int(train_df.duplicated().sum()),
        "top_abs_correlations_with_target": corr_target,
        "leakage_suspects_gt_0_95": leakage_suspects,
    }
    return report


def fit_clean_transform(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    winsor_cols: list[str],
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict]:
    """Fit median imputation & 1st/99th percentile winsorization strictly on Train."""
    tr, va, te = train_df.copy(), val_df.copy(), test_df.copy()
    stats = {"medians": {}, "bounds": {}}

    for col in winsor_cols:
        if col not in tr.columns:
            continue
        med = float(tr[col].median()) if tr[col].notna().any() else 0.0
        lo = float(tr[col].quantile(0.01)) if tr[col].notna().any() else 0.0
        hi = float(tr[col].quantile(0.99)) if tr[col].notna().any() else 1.0
        stats["medians"][col] = med
        stats["bounds"][col] = [lo, hi]
        for d in (tr, va, te):
            d[f"{col}_was_missing"] = d[col].isna().astype(int)
            d[col] = d[col].fillna(med).clip(lo, hi)

    return tr, va, te, stats


def save_eda_report(reports: list[dict], out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(reports, indent=2))
