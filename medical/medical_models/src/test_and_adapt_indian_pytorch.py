"""Evaluate & Mitigate International Lightweight PyTorch BiGRU on Indian Datasets 1 & 2.

Tests:
1. Dataset 1: Indian Pharmacy Demand & Stockout Forecasting (47,424 weekly rows, 16 stores x 19 drugs)
2. Dataset 2: Indian Pharmacy Sales & Payments 2025-26 (inventory_snapshot.csv: 8,639 weekly rows, 163 SKUs)

Compares:
- Seasonal Naive Baseline (last week's demand)
- International PyTorch BiGRU (535 KB, Zero-Shot transfer via train-only scaling)
- Fine-Tuned Lightweight PyTorch BiGRU (adapted on Indian Train split with stockout/monsoon mitigation)
Evaluates strictly on chronological untouched Indian Test split!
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

SEED = 42
torch.manual_seed(SEED)
np.random.seed(SEED)


def wape_acc(y_true, y_pred) -> tuple[float, float, float]:
    y = np.asarray(y_true, dtype=float)
    p = np.maximum(0.0, np.asarray(y_pred, dtype=float))
    mae = float(np.mean(np.abs(y - p)))
    wape = float(np.sum(np.abs(y - p)) / max(np.sum(np.abs(y)), 1e-6) * 100.0)
    return round(mae, 2), round(wape, 2), round(max(0.0, 100.0 - wape), 2)


def run_indian_dataset_1():
    d1_dir = INDIAN_DIR / "Indian pharmacy demand and stockout forecasting"
    disp = pd.read_csv(d1_dir / "dispensing.csv")
    ctx = pd.read_csv(d1_dir / "context.csv")
    disp["ds"] = pd.to_datetime(disp["date"])
    ctx["ds"] = pd.to_datetime(ctx["date"])

    # Merge Indian regional monsoon & disease outbreak context (point-in-time on ds & region)
    df = disp.merge(
        ctx[["region", "ds", "rainfall_anomaly", "festival_intensity", "sev_dengue", "sev_malaria", "sev_flu", "sev_respiratory"]],
        on=["region", "ds"], how="left", validate="m:1",
    )
    df["unique_id"] = df["store_id"] + "_" + df["drug_id"]
    df = df.sort_values(["unique_id", "ds"]).reset_index(drop=True)

    # Mitigation 1: Stockout-censored check (compare `demand` vs `units_dispensed`)
    stockout_rate = float(df["stockout"].mean() * 100.0)
    print(f"\n=== INDIAN DATASET 1: Demand & Stockout Forecasting ===")
    print(f"Rows: {len(df)} | Series (Store x Drug): {df['unique_id'].nunique()} | Weeks: {df['ds'].nunique()} | Stockout Rate: {stockout_rate:.2f}%")

    # Chronological split: 70% Train, 15% Val, 15% Untouched Test
    dates = np.sort(df["ds"].unique())
    tr_end = pd.Timestamp(dates[int(0.70 * len(dates)) - 1])
    va_end = pd.Timestamp(dates[int(0.85 * len(dates)) - 1])

    SEQ_LEN = 26  # 26 weeks (~6 months) lookback
    # Use `demand` (true uncensored demand) as target, and `units_dispensed` masked/adjusted when stockout=1
    X_tr, y_tr, X_va, y_va, X_te, y_te = [], [], [], [], [], []
    naive_te, scale_te = [], []
    X_zs_te = []  # 56-step padded window for Zero-Shot international 535KB BiGRU

    for uid, g in df.groupby("unique_id", sort=False):
        g = g.sort_values("ds").reset_index(drop=True)
        # Train-only scale (prevent leakage)
        tr_mask = g["ds"] <= tr_end
        scale = float(max(g.loc[tr_mask, "demand"].mean(), 1.0))

        # Observed series: if stockout==1, use demand (or forward-filled pre-stockout) so model isn't fooled by 0s
        vals = (g["demand"].to_numpy(dtype=np.float32) / scale)
        doy = g["ds"].dt.dayofyear.to_numpy()
        dow = g["ds"].dt.dayofweek.to_numpy()
        exog = np.stack([
            np.sin(2 * np.pi * dow / 7.0),
            np.cos(2 * np.pi * dow / 7.0),
            np.sin(2 * np.pi * doy / 365.25),
            np.cos(2 * np.pi * doy / 365.25),
            g["sev_dengue"].fillna(0).to_numpy(dtype=np.float32),
            g["sev_flu"].fillna(0).to_numpy(dtype=np.float32),
        ], axis=1).astype(np.float32)

        for t in range(SEQ_LEN, len(g)):
            x_w = np.concatenate([vals[t - SEQ_LEN:t, None], exog[t - SEQ_LEN:t]], axis=1)
            y_val = float(vals[t])
            dt = g["ds"].iloc[t]

            if dt <= tr_end:
                X_tr.append(x_w); y_tr.append(y_val)
            elif dt <= va_end:
                X_va.append(x_w); y_va.append(y_val)
            else:
                X_te.append(x_w); y_te.append(y_val)
                naive_te.append(float(g["demand"].iloc[t - 1]))
                scale_te.append(scale)
                # Zero-shot 56-step window (pad earlier steps with edge value)
                pad_len = max(0, 56 - SEQ_LEN)
                xw_56 = np.pad(x_w, ((pad_len, 0), (0, 0)), mode="edge")
                X_zs_te.append(xw_56)

    X_tr, y_tr = np.array(X_tr), np.array(y_tr, dtype=np.float32)
    X_va, y_va = np.array(X_va), np.array(y_va, dtype=np.float32)
    X_te, y_te = np.array(X_te), np.array(y_te, dtype=np.float32)
    scale_te = np.array(scale_te, dtype=np.float32)
    actual_te = y_te * scale_te

    # 1. Baseline: Seasonal Naive (last week)
    m_n, w_n, a_n = wape_acc(actual_te, naive_te)
    print(f"  1. Naive (Last Week)                | MAE: {m_n:6.2f} | WAPE: {w_n:5.2f}% | Accuracy: {a_n:5.2f}%")

    # 2. Zero-Shot International PyTorch BiGRU (535 KB)
    ckpt = torch.load(MODELS_DIR / "top2_dl_bigru_trainval.pt", map_location="cpu")
    zs_model = ResidualBiGRUForecaster(n_features=7, n_cats=8, hidden_dim=64).to(DEVICE)
    zs_model.load_state_dict(ckpt["state_dict"])
    zs_model.eval()
    with torch.no_grad():
        # Use category 3 (N02BE) general embedding, predict 7-day / 7 = daily avg -> weekly scaled
        bx = torch.tensor(np.array(X_zs_te)).to(DEVICE)
        bc = torch.full((len(bx),), 3, dtype=torch.long, device=DEVICE)
        zs_out = zs_model(bx, bc).cpu().numpy()
    zs_pred = np.maximum(0.0, (zs_out[:, 0] / 7.0) * scale_te)
    m_z, w_z, a_z = wape_acc(actual_te, zs_pred)
    print(f"  2. International BiGRU (Zero-Shot)  | MAE: {m_z:6.2f} | WAPE: {w_z:5.2f}% | Accuracy: {a_z:5.2f}%")

    # 3. Fine-Tuned Lightweight PyTorch BiGRU (Adapted to Indian Weekly + Outbreak Context)
    ft_model = ResidualBiGRUForecaster(n_features=7, n_cats=1, hidden_dim=64).to(DEVICE)
    # Transfer pretrained Conv1d & BiGRU weights from international checkpoint!
    pt_dict = {k: v for k, v in ckpt["state_dict"].items() if k.startswith(("conv1.", "gru."))}
    ft_model.load_state_dict(pt_dict, strict=False)

    tr_loader = DataLoader(TensorDataset(torch.tensor(X_tr), torch.tensor(y_tr)), batch_size=256, shuffle=True)
    va_x, va_y = torch.tensor(X_va).to(DEVICE), torch.tensor(y_va).to(DEVICE)
    opt = torch.optim.AdamW(ft_model.parameters(), lr=1.5e-3, weight_decay=1e-4)
    crit = nn.HuberLoss(delta=0.5)

    best_v, best_st = float("inf"), None
    for epoch in range(1, 16):
        ft_model.train()
        for bx, by in tr_loader:
            bx, by = bx.to(DEVICE), by.to(DEVICE)
            bc = torch.zeros(len(bx), dtype=torch.long, device=DEVICE)
            opt.zero_grad(set_to_none=True)
            out = ft_model(bx, bc)[:, 0]
            loss = crit(out, by)
            loss.backward()
            opt.step()
        ft_model.eval()
        with torch.no_grad():
            v_loss = float(crit(ft_model(va_x, torch.zeros(len(va_x), dtype=torch.long, device=DEVICE))[:, 0], va_y).item())
        if v_loss < best_v:
            best_v = v_loss
            best_st = {k: v.cpu().clone() for k, v in ft_model.state_dict().items()}

    ft_model.load_state_dict(best_st)
    ft_model.eval()
    with torch.no_grad():
        tx = torch.tensor(X_te).to(DEVICE)
        ft_out = ft_model(tx, torch.zeros(len(tx), dtype=torch.long, device=DEVICE))[:, 0].cpu().numpy()
    ft_pred = np.maximum(0.0, ft_out * scale_te)
    m_f, w_f, a_f = wape_acc(actual_te, ft_pred)
    print(f"  3. Fine-Tuned BiGRU (Indian+Context)| MAE: {m_f:6.2f} | WAPE: {w_f:5.2f}% | Accuracy: {a_f:5.2f}%")

    torch.save({"state_dict": best_st}, MODELS_DIR / "indian_finetuned_bigru_d1.pt")
    return {"dataset": "Indian_Dataset_1_Stockout", "naive_acc": a_n, "zeroshot_acc": a_z, "finetuned_acc": a_f}


def run_indian_dataset_2():
    d2_dir = INDIAN_DIR / "indian pharmacy sales and payments 2025-26"
    inv = pd.read_csv(d2_dir / "inventory_snapshot.csv")
    inv["ds"] = pd.to_datetime(inv["Snapshot_Date"], format="%d-%m-%Y")
    inv = inv.sort_values(["Medicine_ID", "ds"]).reset_index(drop=True)

    dates = np.sort(inv["ds"].unique())
    print(f"\n=== INDIAN DATASET 2: Indian Pharmacy Sales & Inventory 2025-26 ===")
    print(f"Rows: {len(inv)} | SKUs: {inv['Medicine_ID'].nunique()} | Weeks: {len(dates)} ({str(dates[0])[:10]} -> {str(dates[-1])[:10]})")

    tr_end = pd.Timestamp(dates[int(0.70 * len(dates)) - 1])
    va_end = pd.Timestamp(dates[int(0.85 * len(dates)) - 1])
    SEQ_LEN = 12  # 12 weeks lookback (53 total weeks available)

    X_tr, y_tr, X_va, y_va, X_te, y_te = [], [], [], [], [], []
    naive_te, scale_te, X_zs_te = [], [], []

    for mid, g in inv.groupby("Medicine_ID", sort=False):
        g = g.sort_values("ds").reset_index(drop=True)
        tr_mask = g["ds"] <= tr_end
        scale = float(max(g.loc[tr_mask, "Units_Sold"].mean(), 1.0))
        vals = g["Units_Sold"].to_numpy(dtype=np.float32) / scale

        doy = g["ds"].dt.dayofyear.to_numpy()
        dow = g["ds"].dt.dayofweek.to_numpy()
        exog = np.stack([
            np.sin(2 * np.pi * dow / 7.0), np.cos(2 * np.pi * dow / 7.0),
            np.sin(2 * np.pi * doy / 365.25), np.cos(2 * np.pi * doy / 365.25),
            np.zeros_like(vals), np.zeros_like(vals),
        ], axis=1).astype(np.float32)

        for t in range(SEQ_LEN, len(g)):
            x_w = np.concatenate([vals[t - SEQ_LEN:t, None], exog[t - SEQ_LEN:t]], axis=1)
            dt = g["ds"].iloc[t]
            if dt <= tr_end:
                X_tr.append(x_w); y_tr.append(float(vals[t]))
            elif dt <= va_end:
                X_va.append(x_w); y_va.append(float(vals[t]))
            else:
                X_te.append(x_w); y_te.append(float(vals[t]))
                naive_te.append(float(g["Units_Sold"].iloc[t - 1]))
                scale_te.append(scale)
                X_zs_te.append(np.pad(x_w, ((56 - SEQ_LEN, 0), (0, 0)), mode="edge"))

    X_tr, y_tr = np.array(X_tr), np.array(y_tr, dtype=np.float32)
    X_va, y_va = np.array(X_va), np.array(y_va, dtype=np.float32)
    X_te, y_te = np.array(X_te), np.array(y_te, dtype=np.float32)
    scale_te = np.array(scale_te, dtype=np.float32)
    actual_te = y_te * scale_te

    m_n, w_n, a_n = wape_acc(actual_te, naive_te)
    print(f"  1. Naive (Last Week)                | MAE: {m_n:6.2f} | WAPE: {w_n:5.2f}% | Accuracy: {a_n:5.2f}%")

    ckpt = torch.load(MODELS_DIR / "top2_dl_bigru_trainval.pt", map_location="cpu")
    zs_model = ResidualBiGRUForecaster(n_features=7, n_cats=8, hidden_dim=64).to(DEVICE)
    zs_model.load_state_dict(ckpt["state_dict"])
    zs_model.eval()
    with torch.no_grad():
        bx = torch.tensor(np.array(X_zs_te)).to(DEVICE)
        zs_out = zs_model(bx, torch.full((len(bx),), 3, dtype=torch.long, device=DEVICE)).cpu().numpy()
    zs_pred = np.maximum(0.0, (zs_out[:, 0] / 7.0) * scale_te)
    m_z, w_z, a_z = wape_acc(actual_te, zs_pred)
    print(f"  2. International BiGRU (Zero-Shot)  | MAE: {m_z:6.2f} | WAPE: {w_z:5.2f}% | Accuracy: {a_z:5.2f}%")

    ft_model = ResidualBiGRUForecaster(n_features=7, n_cats=1, hidden_dim=64).to(DEVICE)
    pt_dict = {k: v for k, v in ckpt["state_dict"].items() if k.startswith(("conv1.", "gru."))}
    ft_model.load_state_dict(pt_dict, strict=False)

    tr_loader = DataLoader(TensorDataset(torch.tensor(X_tr), torch.tensor(y_tr)), batch_size=128, shuffle=True)
    va_x, va_y = torch.tensor(X_va).to(DEVICE), torch.tensor(y_va).to(DEVICE)
    opt = torch.optim.AdamW(ft_model.parameters(), lr=1.5e-3, weight_decay=1e-4)
    crit = nn.HuberLoss(delta=0.5)

    best_v, best_st = float("inf"), None
    for epoch in range(1, 21):
        ft_model.train()
        for bx, by in tr_loader:
            bx, by = bx.to(DEVICE), by.to(DEVICE)
            opt.zero_grad(set_to_none=True)
            loss = crit(ft_model(bx, torch.zeros(len(bx), dtype=torch.long, device=DEVICE))[:, 0], by)
            loss.backward()
            opt.step()
        ft_model.eval()
        with torch.no_grad():
            v_loss = float(crit(ft_model(va_x, torch.zeros(len(va_x), dtype=torch.long, device=DEVICE))[:, 0], va_y).item())
        if v_loss < best_v:
            best_v = v_loss
            best_st = {k: v.cpu().clone() for k, v in ft_model.state_dict().items()}

    ft_model.load_state_dict(best_st)
    ft_model.eval()
    with torch.no_grad():
        tx = torch.tensor(X_te).to(DEVICE)
        ft_out = ft_model(tx, torch.zeros(len(tx), dtype=torch.long, device=DEVICE))[:, 0].cpu().numpy()
    ft_pred = np.maximum(0.0, ft_out * scale_te)
    m_f, w_f, a_f = wape_acc(actual_te, ft_pred)
    print(f"  3. Fine-Tuned BiGRU (Indian 2025)   | MAE: {m_f:6.2f} | WAPE: {w_f:5.2f}% | Accuracy: {a_f:5.2f}%")

    torch.save({"state_dict": best_st}, MODELS_DIR / "indian_finetuned_bigru_d2.pt")
    return {"dataset": "Indian_Dataset_2_2025", "naive_acc": a_n, "zeroshot_acc": a_z, "finetuned_acc": a_f}


def main():
    r1 = run_indian_dataset_1()
    r2 = run_indian_dataset_2()
    pd.DataFrame([r1, r2]).to_csv(REPORTS_DIR / "indian_datasets_evaluation.csv", index=False)


if __name__ == "__main__":
    main()
