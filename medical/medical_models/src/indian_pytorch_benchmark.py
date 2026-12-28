"""Top-Most Indian Medical Demand Forecasting Benchmark — PyTorch BiGRU (MPS) + Ensemble.

Trains ResidualBiGRUForecaster from scratch on MPS using the full enriched Indian
feature set (D1+D3 and D2+D3), then loads Validation/Test predictions from
`reports/indian_preds_*.npz` (LightGBM & CatBoost) to tune an optimal
non-negative Ensemble blend strictly on Validation and evaluate on untouched Test.
"""

from pathlib import Path
import sys
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

ROOT = Path(__file__).resolve().parent.parent
INDIAN_DIR = ROOT.parent / "indian_pharma"
MODELS_DIR = ROOT / "models"
REPORTS_DIR = ROOT / "reports"
sys.path.insert(0, str(ROOT / "src"))

from train_deep_learning_mps import DEVICE, ResidualBiGRUForecaster
from indian_catalog_d3 import enrich_drug_names_with_d3

SEED = 42


def set_seed(s=SEED):
    torch.manual_seed(s)
    np.random.seed(s)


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


def train_pytorch_sequence(X_tr, y_tr, c_tr, X_va, y_va, c_va, X_te, scale_te, n_cats: int, epochs: int, batch_size: int):
    set_seed(SEED)
    n_features = X_tr.shape[2]
    model = ResidualBiGRUForecaster(n_features=n_features, n_cats=n_cats, hidden_dim=64).to(DEVICE)
    tr_loader = DataLoader(
        TensorDataset(torch.tensor(X_tr), torch.tensor(c_tr, dtype=torch.long), torch.tensor(y_tr)),
        batch_size=batch_size, shuffle=True,
    )
    va_x = torch.tensor(X_va).to(DEVICE)
    va_c = torch.tensor(c_va, dtype=torch.long).to(DEVICE)
    va_y = torch.tensor(y_va).to(DEVICE)

    opt = torch.optim.AdamW(model.parameters(), lr=1.5e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    crit = nn.HuberLoss(delta=0.5)

    best_v, best_st = float("inf"), None
    for _ in range(1, epochs + 1):
        model.train()
        for bx, bc, by in tr_loader:
            bx, bc, by = bx.to(DEVICE), bc.to(DEVICE), by.to(DEVICE)
            opt.zero_grad(set_to_none=True)
            loss = crit(model(bx, bc)[:, 0], by)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        sched.step()
        model.eval()
        with torch.no_grad():
            v_loss = float(crit(model(va_x, va_c)[:, 0], va_y).item())
        if v_loss < best_v:
            best_v = v_loss
            best_st = {k: v.cpu().clone() for k, v in model.state_dict().items()}

    model.load_state_dict(best_st)
    model.eval()
    with torch.no_grad():
        va_out = model(va_x, va_c)[:, 0].cpu().numpy()
        tx = torch.tensor(X_te).to(DEVICE)
        # caller supplies te_c via closure? Pass te_c explicitly
    return model, best_st, va_out


def tune_blend_on_val(y_va, preds_va: list[np.ndarray], preds_te: list[np.ndarray]):
    """Grid-search simplex weights on Validation MAE, evaluate on Test."""
    best_w, best_mae = None, float("inf")
    step = 0.05
    grid = np.arange(0.0, 1.0 + 1e-9, step)
    for w0 in grid:
        for w1 in grid:
            w2 = round(1.0 - w0 - w1, 4)
            if w2 < -1e-6:
                continue
            w2 = max(0.0, w2)
            blend_va = w0 * preds_va[0] + w1 * preds_va[1] + w2 * preds_va[2]
            mae = float(np.mean(np.abs(y_va - np.maximum(0.0, blend_va))))
            if mae < best_mae:
                best_mae = mae
                best_w = (round(float(w0), 2), round(float(w1), 2), round(float(w2), 2))
    blend_te = np.maximum(0.0, best_w[0] * preds_te[0] + best_w[1] * preds_te[1] + best_w[2] * preds_te[2])
    return best_w, blend_te


def run_d1_pytorch(salt_stats: pd.DataFrame, prim_stats: pd.DataFrame):
    d1_dir = INDIAN_DIR / "Indian pharmacy demand and stockout forecasting"
    disp = pd.read_csv(d1_dir / "dispensing.csv")
    ctx = pd.read_csv(d1_dir / "context.csv")
    drugs = pd.read_csv(d1_dir / "drugs.csv")
    d3_d1 = enrich_drug_names_with_d3(drugs["name"].tolist(), salt_stats, prim_stats).drop_duplicates(subset=["raw_name"])
    drugs = drugs.merge(d3_d1, left_on="name", right_on="raw_name", how="left").drop(columns=["raw_name"])

    disp["ds"] = pd.to_datetime(disp["date"])
    ctx["ds"] = pd.to_datetime(ctx["date"])
    ctx_cols = [
        "region", "ds", "rainfall_anomaly", "festival_intensity",
        "sev_dengue", "sev_malaria", "sev_flu", "sev_diarrhoeal",
        "sev_respiratory", "sev_typhoid", "sev_chikungunya", "sev_leptospirosis",
    ]
    df = disp.merge(ctx[ctx_cols], on=["region", "ds"], how="left", validate="m:1")
    df = df.merge(drugs[["drug_id", "d3_brand_count", "seasonal_amplitude"]], on="drug_id", how="left")
    df["unique_id"] = df["store_id"] + "_" + df["drug_id"]
    df = df.sort_values(["unique_id", "ds"]).reset_index(drop=True)

    drug_ids = sorted(df["drug_id"].unique())
    drug_map = {d: i for i, d in enumerate(drug_ids)}

    dates = np.sort(df["ds"].unique())
    tr_end = pd.Timestamp(dates[int(0.70 * len(dates)) - 1])
    va_end = pd.Timestamp(dates[int(0.85 * len(dates)) - 1])
    SEQ_LEN = 26

    X_tr, y_tr, c_tr, X_va, y_va, c_va, s_va, X_te, y_te, c_te, s_te = [], [], [], [], [], [], [], [], [], [], []
    for _, g in df.groupby("unique_id", sort=False):
        g = g.sort_values("ds").reset_index(drop=True)
        scale = float(max(g.loc[g["ds"] <= tr_end, "demand"].mean(), 1.0))
        vals = g["demand"].to_numpy(dtype=np.float32) / scale
        woy = g["ds"].dt.isocalendar().week.to_numpy(dtype=np.float32)
        exog = np.stack([
            np.sin(2 * np.pi * woy / 52.0), np.cos(2 * np.pi * woy / 52.0),
            g["rainfall_anomaly"].fillna(0).to_numpy(dtype=np.float32),
            g["festival_intensity"].fillna(0).to_numpy(dtype=np.float32),
            g["sev_dengue"].fillna(0).to_numpy(dtype=np.float32),
            g["sev_malaria"].fillna(0).to_numpy(dtype=np.float32),
            g["sev_flu"].fillna(0).to_numpy(dtype=np.float32),
            g["sev_diarrhoeal"].fillna(0).to_numpy(dtype=np.float32),
            g["sev_respiratory"].fillna(0).to_numpy(dtype=np.float32),
            g["sev_typhoid"].fillna(0).to_numpy(dtype=np.float32),
            g["sev_chikungunya"].fillna(0).to_numpy(dtype=np.float32),
            np.log1p(g["d3_brand_count"].fillna(0).to_numpy(dtype=np.float32)),
        ], axis=1).astype(np.float32)
        did = drug_map[g["drug_id"].iloc[0]]

        for t in range(SEQ_LEN, len(g)):
            xw = np.concatenate([vals[t - SEQ_LEN:t, None], exog[t - SEQ_LEN:t]], axis=1)
            yv, dt = float(vals[t]), g["ds"].iloc[t]
            if dt <= tr_end:
                X_tr.append(xw); y_tr.append(yv); c_tr.append(did)
            elif dt <= va_end:
                X_va.append(xw); y_va.append(yv); c_va.append(did); s_va.append(scale)
            else:
                X_te.append(xw); y_te.append(yv); c_te.append(did); s_te.append(scale)

    X_tr, y_tr, c_tr = np.array(X_tr), np.array(y_tr, dtype=np.float32), np.array(c_tr)
    X_va, y_va, c_va, s_va = np.array(X_va), np.array(y_va, dtype=np.float32), np.array(c_va), np.array(s_va, dtype=np.float32)
    X_te, y_te, c_te, s_te = np.array(X_te), np.array(y_te, dtype=np.float32), np.array(c_te), np.array(s_te, dtype=np.float32)

    model, best_st, va_out = train_pytorch_sequence(X_tr, y_tr, c_tr, X_va, y_va, c_va, X_te, s_te, len(drug_ids), epochs=25, batch_size=256)
    with torch.no_grad():
        te_out = model(torch.tensor(X_te).to(DEVICE), torch.tensor(c_te, dtype=torch.long).to(DEVICE))[:, 0].cpu().numpy()

    va_pt = np.maximum(0.0, va_out * s_va)
    te_pt = np.maximum(0.0, te_out * s_te)
    actual_va = y_va * s_va
    actual_te = y_te * s_te
    res_pt = metrics(actual_te, te_pt)
    torch.save({"state_dict": best_st, "drug_map": drug_map}, MODELS_DIR / "indian_d1_pytorch_bigru.pt")

    npz = np.load(REPORTS_DIR / "indian_preds_d1.npz")
    assert len(npz["y_te"]) == len(actual_te), f"Shape mismatch: {len(npz['y_te'])} vs {len(actual_te)}"
    w, ens_te = tune_blend_on_val(actual_va, [npz["va_cb"], npz["va_lgb"], va_pt], [npz["te_cb"], npz["te_lgb"], te_pt])
    res_ens = metrics(actual_te, ens_te)
    print(f"\n=== DATASET 1 PYTORCH + ENSEMBLE (Weights CB/LGB/PT={w}) ===")
    print(f"  PyTorch BiGRU (MPS) : {res_pt}")
    print(f"  Ensemble (Top-3)    : {res_ens}")
    return {"D1_PyTorch_BiGRU": res_pt, "D1_Ensemble": res_ens}


def run_d2_cat_pytorch():
    d2_dir = INDIAN_DIR / "indian pharmacy sales and payments 2025-26"
    inv = pd.read_csv(d2_dir / "inventory_snapshot.csv")
    mm = pd.read_csv(d2_dir / "medicine_master.csv")
    inv["ds"] = pd.to_datetime(inv["Snapshot_Date"], format="%d-%m-%Y")
    inv = inv.merge(mm[["Medicine_ID", "Medicine_Category", "Standard_Selling_Price_INR"]], on="Medicine_ID", how="left")
    cat_df = inv.groupby(["Medicine_Category", "ds"], as_index=False).agg(Units_Sold=("Units_Sold", "sum"), Avg_Price=("Standard_Selling_Price_INR", "mean"))
    cat_df = cat_df.sort_values(["Medicine_Category", "ds"]).reset_index(drop=True)

    cats = sorted(cat_df["Medicine_Category"].unique())
    cat_map = {c: i for i, c in enumerate(cats)}
    dates = np.sort(cat_df["ds"].unique())
    tr_end = pd.Timestamp(dates[int(0.70 * len(dates)) - 1])
    va_end = pd.Timestamp(dates[int(0.85 * len(dates)) - 1])
    SEQ_LEN = 8

    X_tr, y_tr, c_tr, X_va, y_va, c_va, s_va, X_te, y_te, c_te, s_te = [], [], [], [], [], [], [], [], [], [], []
    for cat, g in cat_df.groupby("Medicine_Category", sort=False):
        g = g.sort_values("ds").reset_index(drop=True)
        scale = float(max(g.loc[g["ds"] <= tr_end, "Units_Sold"].mean(), 1.0))
        vals = g["Units_Sold"].to_numpy(dtype=np.float32) / scale
        woy = g["ds"].dt.isocalendar().week.to_numpy(dtype=np.float32)
        exog = np.stack([np.sin(2 * np.pi * woy / 52.0), np.cos(2 * np.pi * woy / 52.0), g["Avg_Price"].to_numpy(dtype=np.float32) / 500.0], axis=1).astype(np.float32)
        cid = cat_map[cat]
        for t in range(SEQ_LEN, len(g)):
            xw = np.concatenate([vals[t - SEQ_LEN:t, None], exog[t - SEQ_LEN:t]], axis=1)
            yv, dt = float(vals[t]), g["ds"].iloc[t]
            if dt <= tr_end:
                X_tr.append(xw); y_tr.append(yv); c_tr.append(cid)
            elif dt <= va_end:
                X_va.append(xw); y_va.append(yv); c_va.append(cid); s_va.append(scale)
            else:
                X_te.append(xw); y_te.append(yv); c_te.append(cid); s_te.append(scale)

    X_tr, y_tr, c_tr = np.array(X_tr), np.array(y_tr, dtype=np.float32), np.array(c_tr)
    X_va, y_va, c_va, s_va = np.array(X_va), np.array(y_va, dtype=np.float32), np.array(c_va), np.array(s_va, dtype=np.float32)
    X_te, y_te, c_te, s_te = np.array(X_te), np.array(y_te, dtype=np.float32), np.array(c_te), np.array(s_te, dtype=np.float32)

    model, best_st, va_out = train_pytorch_sequence(X_tr, y_tr, c_tr, X_va, y_va, c_va, X_te, s_te, len(cats), epochs=40, batch_size=32)
    with torch.no_grad():
        te_out = model(torch.tensor(X_te).to(DEVICE), torch.tensor(c_te, dtype=torch.long).to(DEVICE))[:, 0].cpu().numpy()

    va_pt, te_pt = np.maximum(0.0, va_out * s_va), np.maximum(0.0, te_out * s_te)
    actual_va, actual_te = y_va * s_va, y_te * s_te
    res_pt = metrics(actual_te, te_pt)
    torch.save({"state_dict": best_st, "cat_map": cat_map}, MODELS_DIR / "indian_d2_cat_pytorch_bigru.pt")

    npz = np.load(REPORTS_DIR / "indian_preds_d2_cat.npz")
    w, ens_te = tune_blend_on_val(actual_va, [npz["va_cb"], npz["va_lgb"], va_pt], [npz["te_cb"], npz["te_lgb"], te_pt])
    res_ens = metrics(actual_te, ens_te)
    print(f"\n=== DATASET 2A (CATEGORY-LEVEL) PYTORCH + ENSEMBLE (Weights CB/LGB/PT={w}) ===")
    print(f"  PyTorch BiGRU (MPS) : {res_pt}")
    print(f"  Ensemble (Top-3)    : {res_ens}")
    return {"D2_Cat_PyTorch_BiGRU": res_pt, "D2_Cat_Ensemble": res_ens}


if __name__ == "__main__":
    salt_stats = pd.read_csv(MODELS_DIR / "indian_d3_salt_stats.csv")
    prim_stats = pd.read_csv(MODELS_DIR / "indian_d3_primary_salt_stats.csv")
    r1 = run_d1_pytorch(salt_stats, prim_stats)
    r2 = run_d2_cat_pytorch()

    tab = pd.read_csv(REPORTS_DIR / "indian_tabular_benchmark.csv", index_col=0)
    dl = pd.DataFrame({**r1, **r2}).T
    full = pd.concat([tab, dl], axis=0)
    full.to_csv(REPORTS_DIR / "indian_full_benchmark.csv")
    print("\n=== FULL INDIAN BENCHMARK SAVED TO reports/indian_full_benchmark.csv ===")
    print(full.to_string())
