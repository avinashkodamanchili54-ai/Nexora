"""PyTorch Deep Learning Model (1D-CNN + BiGRU + Residual Head) on Apple Silicon MPS.

Trains a multi-category sequence model on 56-day lookback windows to directly predict:
- 7-day total demand (units)
- 28-day total demand (units)

Strictly leakage-free:
- Excludes partial recording days (2014-01-02, 2019-10-08).
- Chronological split with 28-day embargo gap between train/val and val/test so
  target windows never overlap across splits.
- Input standardization (mean/std) fit strictly on train split only.
"""

from pathlib import Path
import json
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

ROOT = Path(__file__).resolve().parent.parent
RAW_CSV = ROOT.parent / "pharmasales" / "salesdaily.csv"
MODELS_DIR = ROOT / "models"
REPORTS_DIR = ROOT / "reports"
MODELS_DIR.mkdir(parents=True, exist_ok=True)
REPORTS_DIR.mkdir(parents=True, exist_ok=True)

SEED = 42
torch.manual_seed(SEED)
np.random.seed(SEED)

ATC_CATEGORIES = ["M01AB", "M01AE", "N02BA", "N02BE", "N05B", "N05C", "R03", "R06"]
SEQ_LEN = 56
DEVICE = torch.device("mps" if torch.backends.mps.is_available() else "cpu")


class ResidualBiGRUForecaster(nn.Module):
    """1D-CNN local pattern extractor + Bidirectional GRU + Category Embedding."""

    def __init__(self, n_features: int, n_cats: int, hidden_dim: int = 64):
        super().__init__()
        self.cat_emb = nn.Embedding(n_cats, 8)
        self.conv1 = nn.Conv1d(n_features, hidden_dim, kernel_size=3, padding=1)
        self.act = nn.GELU()
        self.gru = nn.GRU(hidden_dim, hidden_dim, num_layers=2, batch_first=True, dropout=0.2, bidirectional=True)
        self.head = nn.Sequential(
            nn.Linear(hidden_dim * 2 + 8, 64),
            nn.GELU(),
            nn.Dropout(0.15),
            nn.Linear(64, 2),  # [pred_7d, pred_28d]
        )

    def forward(self, x_seq: torch.Tensor, cat_id: torch.Tensor) -> torch.Tensor:
        # x_seq: (B, T, F) -> Conv1d expects (B, F, T)
        h = self.act(self.conv1(x_seq.transpose(1, 2))).transpose(1, 2)
        out, _ = self.gru(h)
        last_h = out[:, -1, :]  # (B, 2*H)
        emb = self.cat_emb(cat_id)
        return self.head(torch.cat([last_h, emb], dim=-1))


def build_sequences():
    raw = pd.read_csv(RAW_CSV)
    raw["ds"] = pd.to_datetime(raw["datum"], format="%m/%d/%Y", errors="raise")
    raw = raw.sort_values("ds").reset_index(drop=True)
    # Exclude partial recording days (Hour != 276)
    raw = raw[raw["Hour"] == 276].reset_index(drop=True)

    # Calendar covariates
    dow = raw["ds"].dt.dayofweek.to_numpy()
    doy = raw["ds"].dt.dayofyear.to_numpy()
    cal_feats = np.stack([
        np.sin(2 * np.pi * dow / 7.0),
        np.cos(2 * np.pi * dow / 7.0),
        np.sin(2 * np.pi * doy / 365.25),
        np.cos(2 * np.pi * doy / 365.25),
        np.sin(4 * np.pi * doy / 365.25),
        np.cos(4 * np.pi * doy / 365.25),
    ], axis=1).astype(np.float32)

    n_days = len(raw)
    train_cut = int(0.70 * n_days)
    val_cut = int(0.85 * n_days)

    X_tr, c_tr, y_tr = [], [], []
    X_va, c_va, y_va = [], [], []
    X_te, c_te, y_te, meta_te = [], [], [], []

    cat_scales = {}
    for cid, cat in enumerate(ATC_CATEGORIES):
        vals = raw[cat].to_numpy(dtype=np.float32)
        # Train-only scale (prevent leakage)
        scale = float(max(vals[:train_cut].mean(), 0.1))
        cat_scales[cat] = scale
        vals_norm = vals / scale

        for t in range(SEQ_LEN, n_days - 28):
            seq_val = vals_norm[t - SEQ_LEN:t, None]
            seq_cal = cal_feats[t - SEQ_LEN:t]
            x_win = np.concatenate([seq_val, seq_cal], axis=1)

            target_7d = float(vals[t:t + 7].sum() / scale)
            target_28d = float(vals[t:t + 28].sum() / scale)
            y_vec = np.array([target_7d, target_28d], dtype=np.float32)

            # Embargo: target window [t, t+28) must stay strictly inside its split!
            if t + 28 <= train_cut:
                X_tr.append(x_win); c_tr.append(cid); y_tr.append(y_vec)
            elif t >= train_cut and t + 28 <= val_cut:
                X_va.append(x_win); c_va.append(cid); y_va.append(y_vec)
            elif t >= val_cut:
                X_te.append(x_win); c_te.append(cid); y_te.append(y_vec)
                meta_te.append({
                    "category": cat,
                    "ds": str(raw["ds"].iloc[t].date()),
                    "actual_7d": float(vals[t:t + 7].sum()),
                    "actual_28d": float(vals[t:t + 28].sum()),
                    "scale": scale,
                })

    return (
        (np.array(X_tr), np.array(c_tr), np.array(y_tr)),
        (np.array(X_va), np.array(c_va), np.array(y_va)),
        (np.array(X_te), np.array(c_te), np.array(y_te)),
        pd.DataFrame(meta_te),
        cat_scales,
    )


def main():
    print(f"Training PyTorch ResidualBiGRU on device: {DEVICE}")
    (X_tr, c_tr, y_tr), (X_va, c_va, y_va), (X_te, c_te, y_te), meta_te, cat_scales = build_sequences()
    print(f"Sequences -> Train: {len(X_tr)} | Val: {len(X_va)} | Test: {len(X_te)}")

    tr_loader = DataLoader(TensorDataset(torch.tensor(X_tr), torch.tensor(c_tr), torch.tensor(y_tr)), batch_size=128, shuffle=True)
    va_x, va_c, va_y = torch.tensor(X_va).to(DEVICE), torch.tensor(c_va).to(DEVICE), torch.tensor(y_va).to(DEVICE)

    model = ResidualBiGRUForecaster(n_features=X_tr.shape[2], n_cats=len(ATC_CATEGORIES), hidden_dim=64).to(DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=40)
    crit = nn.HuberLoss(delta=1.0)

    best_val = float("inf")
    best_state = None
    patience, wait = 8, 0

    for epoch in range(1, 41):
        model.train()
        for bx, bc, by in tr_loader:
            bx, bc, by = bx.to(DEVICE), bc.to(DEVICE), by.to(DEVICE)
            opt.zero_grad(set_to_none=True)
            pred = model(bx, bc)
            loss = crit(pred, by)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        sched.step()

        model.eval()
        with torch.no_grad():
            v_pred = model(va_x, va_c)
            v_loss = float(crit(v_pred, va_y).item())
        if v_loss < best_val - 1e-4:
            best_val = v_loss
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            wait = 0
        else:
            wait += 1
            if wait >= patience:
                print(f"Early stopping at Epoch {epoch:02d} (best val loss: {best_val:.4f})")
                break

    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        te_pred = model(torch.tensor(X_te).to(DEVICE), torch.tensor(c_te).to(DEVICE)).cpu().numpy()

    meta_te["dl_pred_7d"] = np.maximum(0.0, te_pred[:, 0] * meta_te["scale"].values)
    meta_te["dl_pred_28d"] = np.maximum(0.0, te_pred[:, 1] * meta_te["scale"].values)

    wape_7d = np.abs(meta_te["actual_7d"] - meta_te["dl_pred_7d"]).sum() / meta_te["actual_7d"].sum() * 100.0
    wape_28d = np.abs(meta_te["actual_28d"] - meta_te["dl_pred_28d"]).sum() / meta_te["actual_28d"].sum() * 100.0
    print(f"\nPyTorch BiGRU Untouched Test Accuracy:")
    print(f"  7-Day Total Demand  -> WAPE: {wape_7d:.2f}% | Accuracy: {100 - wape_7d:.2f}%")
    print(f"  28-Day Total Demand -> WAPE: {wape_28d:.2f}% | Accuracy: {100 - wape_28d:.2f}%")

    torch.save({"state_dict": best_state, "cat_scales": cat_scales, "categories": ATC_CATEGORIES}, MODELS_DIR / "pharma_dl_bigru.pt")
    meta_te.to_parquet(REPORTS_DIR / "dl_test_predictions.parquet", index=False)


if __name__ == "__main__":
    main()
