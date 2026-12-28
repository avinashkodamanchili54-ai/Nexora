"""Stage 1 PyTorch Causal GRU + Temporal Attention for Early Sepsis Warning.

Uses strictly unidirectional (causal) 24-hour sliding windows over standardized hourly
observations, AMP + GradScaler, BCEWithLogitsLoss(pos_weight), and ensemble blending
with LightGBM + CatBoost.
"""

import argparse
from pathlib import Path
import sys
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.amp import GradScaler, autocast
from torch.utils.data import DataLoader, Dataset
from sklearn.calibration import IsotonicRegression
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = ROOT / "models"
REPORTS_DIR = ROOT / "reports"
sys.path.insert(0, str(ROOT / "src"))

from features_temporal import build_feature_table, get_patient_splits
from evaluate_clinical import evaluate_clinical_predictions

SEED = 42


def set_seed(s=SEED):
    torch.manual_seed(s)
    np.random.seed(s)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(s)


def get_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


class CausalSequenceDataset(Dataset):
    """Builds 24h causal windows on the fly per row without duplicating 24x memory."""

    def __init__(self, X: np.ndarray, y: np.ndarray, patient_ids: np.ndarray, seq_len: int = 24):
        self.X = X.astype(np.float32)
        self.y = y.astype(np.float32)
        self.seq_len = seq_len

        # Precompute start index of each patient's stay for each row
        self.stay_starts = np.zeros(len(X), dtype=np.int32)
        cur_start = 0
        for i in range(1, len(patient_ids)):
            if patient_ids[i] != patient_ids[i - 1]:
                cur_start = i
            self.stay_starts[i] = cur_start

    def __len__(self) -> int:
        return len(self.X)

    def __getitem__(self, idx: int):
        s = max(int(self.stay_starts[idx]), idx - self.seq_len + 1)
        win = self.X[s:idx + 1]
        if len(win) < self.seq_len:
            pad = np.repeat(win[:1], self.seq_len - len(win), axis=0)
            win = np.concatenate([pad, win], axis=0)
        return torch.from_numpy(win), torch.tensor(self.y[idx], dtype=torch.float32)


class CausalGRUSepsis(nn.Module):
    def __init__(self, n_features: int, hidden_dim: int = 64):
        super().__init__()
        self.in_proj = nn.Sequential(nn.Linear(n_features, hidden_dim), nn.LayerNorm(hidden_dim), nn.SiLU())
        # Strictly causal (bidirectional=False)! Never peeks into future ICU hours.
        self.gru = nn.GRU(hidden_dim, hidden_dim, num_layers=2, batch_first=True, dropout=0.2, bidirectional=False)
        self.attn = nn.Linear(hidden_dim, 1)
        self.head = nn.Sequential(
            nn.LayerNorm(hidden_dim * 2),
            nn.SiLU(),
            nn.Dropout(0.2),
            nn.Linear(hidden_dim * 2, 1),
        )

    def forward(self, x):
        h = self.in_proj(x)
        out, _ = self.gru(h)
        w = torch.softmax(self.attn(out), dim=1)
        ctx = torch.sum(w * out, dim=1)
        feat = torch.cat([out[:, -1, :], ctx], dim=-1)
        return self.head(feat).squeeze(-1)


def predict_loader(model, loader: DataLoader, device: torch.device) -> np.ndarray:
    model.eval()
    probs = []
    with torch.no_grad():
        for bx, _ in loader:
            bx = bx.to(device)
            probs.append(torch.sigmoid(model(bx)).cpu().numpy())
    return np.concatenate(probs, axis=0)


def tune_utility_threshold(pids: np.ndarray, y_val: np.ndarray, p_val: np.ndarray) -> float:
    best_t, best_u = 0.5, -1.0
    for t in np.arange(0.05, 0.55, 0.05):
        m = evaluate_clinical_predictions(pids, y_val, p_val, threshold=float(t))
        if m["Utility_Score"] > best_u:
            best_u = m["Utility_Score"]
            best_t = float(t)
    return round(best_t, 3)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=str, default=None)
    parser.add_argument("--max-patients-a", type=int, default=6000)
    parser.add_argument("--max-patients-b", type=int, default=3000)
    parser.add_argument("--epochs", type=int, default=8)
    args = parser.parse_args()

    set_seed(SEED)
    device = get_device()
    use_amp = device.type == "cuda"
    raw_dir = Path(args.data_dir) if args.data_dir else (ROOT / "data" / "raw")

    tr_files, va_files, te_files, ext_files = get_patient_splits(
        raw_dir, seed=SEED, max_patients_a=args.max_patients_a, max_patients_b=args.max_patients_b
    )
    tr_df, feat_cols, medians = build_feature_table(tr_files, train_medians=None)
    va_df, _, _ = build_feature_table(va_files, train_medians=medians)
    te_df, _, _ = build_feature_table(te_files, train_medians=medians)
    ex_df, _, _ = build_feature_table(ext_files, train_medians=medians)

    scaler = StandardScaler()
    X_tr = np.clip(scaler.fit_transform(tr_df[feat_cols].to_numpy()), -6.0, 6.0)
    X_va = np.clip(scaler.transform(va_df[feat_cols].to_numpy()), -6.0, 6.0)
    X_te = np.clip(scaler.transform(te_df[feat_cols].to_numpy()), -6.0, 6.0)
    X_ex = np.clip(scaler.transform(ex_df[feat_cols].to_numpy()), -6.0, 6.0)

    y_tr = tr_df["SepsisLabel"].to_numpy()
    y_va = va_df["SepsisLabel"].to_numpy()
    y_te = te_df["SepsisLabel"].to_numpy()
    y_ex = ex_df["SepsisLabel"].to_numpy()

    tr_ds = CausalSequenceDataset(X_tr, y_tr, tr_df["patient_id"].to_numpy(), seq_len=24)
    va_ds = CausalSequenceDataset(X_va, y_va, va_df["patient_id"].to_numpy(), seq_len=24)
    te_ds = CausalSequenceDataset(X_te, y_te, te_df["patient_id"].to_numpy(), seq_len=24)
    ex_ds = CausalSequenceDataset(X_ex, y_ex, ex_df["patient_id"].to_numpy(), seq_len=24)

    tr_loader = DataLoader(tr_ds, batch_size=512, shuffle=True)
    va_loader = DataLoader(va_ds, batch_size=1024, shuffle=False)
    te_loader = DataLoader(te_ds, batch_size=1024, shuffle=False)
    ex_loader = DataLoader(ex_ds, batch_size=1024, shuffle=False)

    pos_w = min(float((y_tr == 0).sum() / max((y_tr == 1).sum(), 1)), 15.0)
    model = CausalGRUSepsis(n_features=len(feat_cols), hidden_dim=64).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=1.5e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)
    grad_scaler = GradScaler(enabled=use_amp)
    crit = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([pos_w], device=device))

    best_loss, best_st = float("inf"), None
    for ep in range(1, args.epochs + 1):
        model.train()
        for bx, by in tr_loader:
            bx, by = bx.to(device), by.to(device)
            opt.zero_grad(set_to_none=True)
            with autocast(device_type=device.type, enabled=use_amp):
                loss = crit(model(bx), by)
            grad_scaler.scale(loss).backward()
            grad_scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            grad_scaler.step(opt)
            grad_scaler.update()
        sched.step()

        model.eval()
        v_loss = 0.0
        with torch.no_grad():
            for bx, by in va_loader:
                bx, by = bx.to(device), by.to(device)
                v_loss += float(crit(model(bx), by).item()) * len(bx)
        v_loss /= max(len(va_ds), 1)
        print(f"CausalGRU Epoch {ep}/{args.epochs} | val_loss={v_loss:.4f}", flush=True)
        if v_loss < best_loss:
            best_loss = v_loss
            best_st = {k: v.cpu().clone() for k, v in model.state_dict().items()}

    model.load_state_dict(best_st)
    va_raw, te_raw, ex_raw = predict_loader(model, va_loader, device), predict_loader(model, te_loader, device), predict_loader(model, ex_loader, device)
    iso_pt = IsotonicRegression(out_of_bounds="clip").fit(va_raw, y_va)
    va_pt, te_pt, ex_pt = iso_pt.predict(va_raw), iso_pt.predict(te_raw), iso_pt.predict(ex_raw)

    thr_pt = tune_utility_threshold(va_df["patient_id"].to_numpy(), y_va, va_pt)
    torch.save({"state_dict": best_st, "scaler": scaler, "iso": iso_pt, "feat_cols": feat_cols, "medians": medians, "threshold": thr_pt}, MODELS_DIR / "sepsis_causal_gru.pt")

    res = {
        "PyTorch_CausalGRU_HospA": evaluate_clinical_predictions(te_df["patient_id"].to_numpy(), y_te, te_pt, thr_pt, ages=te_df["Age"].to_numpy()),
        "PyTorch_CausalGRU_HospB_Ext": evaluate_clinical_predictions(ex_df["patient_id"].to_numpy(), y_ex, ex_pt, thr_pt, ages=ex_df["Age"].to_numpy()),
    }

    npz = np.load(REPORTS_DIR / "preds_tabular.npz", allow_pickle=True)
    va_ens = 0.4 * npz["va_lgb"] + 0.4 * npz["va_cb"] + 0.2 * va_pt
    te_ens = 0.4 * npz["te_lgb"] + 0.4 * npz["te_cb"] + 0.2 * te_pt
    ex_ens = 0.4 * npz["ex_lgb"] + 0.4 * npz["ex_cb"] + 0.2 * ex_pt
    thr_ens = tune_utility_threshold(va_df["patient_id"].to_numpy(), y_va, va_ens)
    res["Ensemble_HospA"] = evaluate_clinical_predictions(te_df["patient_id"].to_numpy(), y_te, te_ens, thr_ens, ages=te_df["Age"].to_numpy())
    res["Ensemble_HospB_Ext"] = evaluate_clinical_predictions(ex_df["patient_id"].to_numpy(), y_ex, ex_ens, thr_ens, ages=ex_df["Age"].to_numpy())

    tab_df = pd.read_csv(REPORTS_DIR / "sepsis_tabular_benchmark.csv", index_col=0)
    dl_df = pd.DataFrame({k: {m: v for m, v in vals.items() if m != "Age_AUROC_Slices"} for k, vals in res.items()}).T
    full_df = pd.concat([tab_df, dl_df], axis=0)
    full_df.to_csv(REPORTS_DIR / "sepsis_full_benchmark.csv")
    print("\n=== FULL STAGE 1 SEPSIS BENCHMARK (HOSPITAL A TEST + HOSPITAL B EXTERNAL) ===")
    print(full_df.to_string())
    print("\nPyTorch CausalGRU Age AUROC Slices (HospA):", res["PyTorch_CausalGRU_HospA"].get("Age_AUROC_Slices"))


if __name__ == "__main__":
    main()
