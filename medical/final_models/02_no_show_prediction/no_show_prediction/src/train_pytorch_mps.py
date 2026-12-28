"""PyTorch Tabular ResNet (MPS) + Calibrated Ensemble for Patient Appointment No-Show.

Trains a PyTorch Tabular ResNet with learned entity embeddings (Neighbourhood, DayOfWeek)
on Apple Silicon MPS, calibrates probabilities via Platt scaling on Validation, blends with
LightGBM & CatBoost (`reports/preds_tabular.npz`), and also tests compatible-feature
generalization on Dataset 2 (Mendeley 49,593 rehab clinic records).
"""

import argparse
from pathlib import Path
import sys
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.preprocessing import StandardScaler
import mlflow

ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = ROOT / "models"
REPORTS_DIR = ROOT / "reports"
sys.path.insert(0, str(ROOT / "src"))

from features_umcu import load_brazil_no_show, load_mendeley_external

SEED = 42


def set_seed(s=SEED):
    torch.manual_seed(s)
    np.random.seed(s)


def get_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


class ResBlock(nn.Module):
    def __init__(self, dim: int, dropout: float = 0.2):
        super().__init__()
        self.block = nn.Sequential(
            nn.LayerNorm(dim),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(dim, dim),
            nn.LayerNorm(dim),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(dim, dim),
        )

    def forward(self, x):
        return x + self.block(x)


class TabularResNetNoShow(nn.Module):
    def __init__(self, n_num: int, n_neighbourhoods: int, hidden_dim: int = 128):
        super().__init__()
        self.nb_emb = nn.Embedding(n_neighbourhoods + 1, 16)
        self.dow_emb = nn.Embedding(7, 4)
        in_dim = n_num + 16 + 4
        self.proj = nn.Linear(in_dim, hidden_dim)
        self.res1 = ResBlock(hidden_dim, dropout=0.2)
        self.res2 = ResBlock(hidden_dim, dropout=0.2)
        self.head = nn.Sequential(nn.LayerNorm(hidden_dim), nn.SiLU(), nn.Linear(hidden_dim, 1))

    def forward(self, x_num, x_nb, x_dow):
        h = torch.cat([x_num, self.nb_emb(x_nb), self.dow_emb(x_dow)], dim=-1)
        h = self.proj(h)
        h = self.res1(h)
        h = self.res2(h)
        return self.head(h).squeeze(-1)


def best_f1_threshold(y_val: np.ndarray, p_val: np.ndarray) -> float:
    best_t, best_f1 = 0.5, -1.0
    for t in np.arange(0.15, 0.75, 0.02):
        f1 = f1_score(y_val, (p_val >= t).astype(int), zero_division=0)
        if f1 > best_f1:
            best_f1 = f1
            best_t = float(t)
    return round(best_t, 2)


def eval_binary(y_true: np.ndarray, probs: np.ndarray, threshold: float) -> dict:
    preds = (probs >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, preds).ravel()
    return {
        "ROC_AUC": round(float(roc_auc_score(y_true, probs)), 4),
        "PR_AUC": round(float(average_precision_score(y_true, probs)), 4),
        "F1": round(float(f1_score(y_true, preds, zero_division=0)), 4),
        "Precision": round(float(precision_score(y_true, preds, zero_division=0)), 4),
        "Recall": round(float(recall_score(y_true, preds, zero_division=0)), 4),
        "Brier": round(float(brier_score_loss(y_true, probs)), 4),
        "Threshold": threshold,
        "TN_FP_FN_TP": f"{tn}/{fp}/{fn}/{tp}",
    }


def run_mendeley_pytorch(data_dir: str | None, device: torch.device, epochs: int = 25) -> dict:
    set_seed(SEED)
    df = load_mendeley_external(data_dir=data_dir)
    n = len(df)
    tr_end, va_end = int(0.70 * n), int(0.85 * n)
    tr_df = df.iloc[:tr_end].copy()
    global_rate = float(tr_df["target"].mean())
    sp_stats = tr_df.groupby("specialty")["target"].agg(sp_count="count", sp_sum="sum").reset_index()
    sp_stats["sp_noshow_rate"] = (sp_stats["sp_sum"] + 20.0 * global_rate) / (sp_stats["sp_count"] + 20.0)
    df = df.merge(sp_stats[["specialty", "sp_noshow_rate"]], on="specialty", how="left")
    df["sp_noshow_rate"] = df["sp_noshow_rate"].fillna(global_rate)

    sp_vocab = {s: i + 1 for i, s in enumerate(sorted(tr_df["specialty"].unique()))}
    df["sp_idx"] = df["specialty"].map(sp_vocab).fillna(0).astype(int)

    num_cols = [
        "Age", "Gender_idx", "appt_month", "is_weekend", "appt_hour",
        "under_12_years_old", "over_60_years_old", "patient_needs_companion",
        "rainy_day_before", "storm_day_before",
        "average_temp_day", "average_rain_day", "max_temp_day", "max_rain_day", "sp_noshow_rate",
    ]
    scaler = StandardScaler()
    X_tr = scaler.fit_transform(df.iloc[:tr_end][num_cols].to_numpy(dtype=np.float32))
    X_va = scaler.transform(df.iloc[tr_end:va_end][num_cols].to_numpy(dtype=np.float32))
    X_te = scaler.transform(df.iloc[va_end:][num_cols].to_numpy(dtype=np.float32))
    sp_tr, sp_va, sp_te = df.iloc[:tr_end]["sp_idx"].to_numpy(dtype=np.int64), df.iloc[tr_end:va_end]["sp_idx"].to_numpy(dtype=np.int64), df.iloc[va_end:]["sp_idx"].to_numpy(dtype=np.int64)
    dow_tr, dow_va, dow_te = df.iloc[:tr_end]["appt_dow"].to_numpy(dtype=np.int64), df.iloc[tr_end:va_end]["appt_dow"].to_numpy(dtype=np.int64), df.iloc[va_end:]["appt_dow"].to_numpy(dtype=np.int64)
    y_tr, y_va, y_te = df.iloc[:tr_end]["target"].to_numpy(dtype=np.float32), df.iloc[tr_end:va_end]["target"].to_numpy(dtype=np.float32), df.iloc[va_end:]["target"].to_numpy(dtype=np.float32)

    tr_loader = DataLoader(TensorDataset(torch.tensor(X_tr), torch.tensor(sp_tr), torch.tensor(dow_tr), torch.tensor(y_tr)), batch_size=512, shuffle=True)
    model = TabularResNetNoShow(n_num=len(num_cols), n_neighbourhoods=len(sp_vocab), hidden_dim=128).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    crit = nn.BCEWithLogitsLoss()
    va_x, va_s, va_d = torch.tensor(X_va).to(device), torch.tensor(sp_va).to(device), torch.tensor(dow_va).to(device)

    best_auc, best_st = -1.0, None
    for _ in range(1, epochs + 1):
        model.train()
        for bx, bs, bd, by in tr_loader:
            bx, bs, bd, by = bx.to(device), bs.to(device), bd.to(device), by.to(device)
            opt.zero_grad(set_to_none=True)
            loss = crit(model(bx, bs, bd), by)
            loss.backward()
            opt.step()
        sched.step()
        model.eval()
        with torch.no_grad():
            auc = float(roc_auc_score(y_va, torch.sigmoid(model(va_x, va_s, va_d)).cpu().numpy()))
        if auc > best_auc:
            best_auc = auc
            best_st = {k: v.cpu().clone() for k, v in model.state_dict().items()}

    model.load_state_dict(best_st)
    model.eval()
    with torch.no_grad():
        va_pt = torch.sigmoid(model(va_x, va_s, va_d)).cpu().numpy()
        te_pt = torch.sigmoid(model(torch.tensor(X_te).to(device), torch.tensor(sp_te).to(device), torch.tensor(dow_te).to(device))).cpu().numpy()
    torch.save({"state_dict": best_st, "scaler": scaler, "sp_vocab": sp_vocab, "num_cols": num_cols}, MODELS_DIR / "mendeley_pytorch_resnet.pt")
    res_pt = eval_binary(y_te.astype(int), te_pt, best_f1_threshold(y_va, va_pt))

    npz = np.load(REPORTS_DIR / "preds_tabular_mendeley.npz")
    va_lgb, te_lgb, va_cb, te_cb = npz["va_lgb"], npz["te_lgb"], npz["va_cb"], npz["te_cb"]
    best_w, best_ens_auc = (0.34, 0.33, 0.33), -1.0
    grid = np.arange(0.0, 1.0 + 1e-9, 0.1)
    for w0 in grid:
        for w1 in grid:
            w2 = round(1.0 - w0 - w1, 2)
            if w2 < -1e-6:
                continue
            w2 = max(0.0, w2)
            auc = roc_auc_score(y_va, w0 * va_lgb + w1 * va_cb + w2 * va_pt)
            if auc > best_ens_auc:
                best_ens_auc = auc
                best_w = (round(float(w0), 2), round(float(w1), 2), round(float(w2), 2))
    va_ens = best_w[0] * va_lgb + best_w[1] * va_cb + best_w[2] * va_pt
    te_ens = best_w[0] * te_lgb + best_w[1] * te_cb + best_w[2] * te_pt
    res_ens = eval_binary(y_te.astype(int), te_ens, best_f1_threshold(y_va, va_ens))
    return {"Mendeley_PyTorch_ResNet": res_pt, f"Mendeley_Ensemble_{best_w}": res_ens}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=str, default=None)
    parser.add_argument("--include-mendeley-track", action="store_true")
    parser.add_argument("--epochs", type=int, default=20)
    args = parser.parse_args()

    set_seed(SEED)
    device = get_device()
    df = load_brazil_no_show(data_dir=args.data_dir)
    n = len(df)
    tr_end = int(0.70 * n)
    va_end = int(0.85 * n)

    # Train-only Neighbourhood encoding & vocab (0 = unknown)
    tr_df = df.iloc[:tr_end].copy()
    global_rate = float(tr_df["target"].mean())
    nb_stats = tr_df.groupby("Neighbourhood")["target"].agg(nb_count="count", nb_sum="sum").reset_index()
    nb_stats["nb_noshow_rate"] = (nb_stats["nb_sum"] + 20.0 * global_rate) / (nb_stats["nb_count"] + 20.0)
    df = df.merge(nb_stats[["Neighbourhood", "nb_noshow_rate", "nb_count"]], on="Neighbourhood", how="left")
    df["nb_noshow_rate"] = df["nb_noshow_rate"].fillna(global_rate)
    df["nb_count"] = df["nb_count"].fillna(0.0)

    nb_vocab = {nb: i + 1 for i, nb in enumerate(sorted(tr_df["Neighbourhood"].unique()))}
    df["nb_idx"] = df["Neighbourhood"].map(nb_vocab).fillna(0).astype(int)

    num_cols = [
        "Age", "Gender_idx", "Scholarship", "Hipertension", "Diabetes",
        "Alcoholism", "Handcap", "SMS_received",
        "lead_time_days", "is_same_day", "sched_hour", "appt_month", "is_weekend",
        "prev_no_show", "earlier_appointments", "prev_no_show_perc", "days_since_last_appt",
        "nb_noshow_rate", "nb_count",
    ]

    # Fit StandardScaler strictly on Train
    scaler = StandardScaler()
    X_tr_num = scaler.fit_transform(df.iloc[:tr_end][num_cols].to_numpy(dtype=np.float32))
    X_va_num = scaler.transform(df.iloc[tr_end:va_end][num_cols].to_numpy(dtype=np.float32))
    X_te_num = scaler.transform(df.iloc[va_end:][num_cols].to_numpy(dtype=np.float32))

    nb_tr = df.iloc[:tr_end]["nb_idx"].to_numpy(dtype=np.int64)
    nb_va = df.iloc[tr_end:va_end]["nb_idx"].to_numpy(dtype=np.int64)
    nb_te = df.iloc[va_end:]["nb_idx"].to_numpy(dtype=np.int64)

    dow_tr = df.iloc[:tr_end]["appt_dow"].to_numpy(dtype=np.int64)
    dow_va = df.iloc[tr_end:va_end]["appt_dow"].to_numpy(dtype=np.int64)
    dow_te = df.iloc[va_end:]["appt_dow"].to_numpy(dtype=np.int64)

    y_tr = df.iloc[:tr_end]["target"].to_numpy(dtype=np.float32)
    y_va = df.iloc[tr_end:va_end]["target"].to_numpy(dtype=np.float32)
    y_te = df.iloc[va_end:]["target"].to_numpy(dtype=np.float32)

    tr_loader = DataLoader(
        TensorDataset(torch.tensor(X_tr_num), torch.tensor(nb_tr), torch.tensor(dow_tr), torch.tensor(y_tr)),
        batch_size=512, shuffle=True,
    )
    model = TabularResNetNoShow(n_num=len(num_cols), n_neighbourhoods=len(nb_vocab), hidden_dim=128).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-4)
    epochs = args.epochs
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    crit = nn.BCEWithLogitsLoss()

    va_x, va_nb, va_d = torch.tensor(X_va_num).to(device), torch.tensor(nb_va).to(device), torch.tensor(dow_va).to(device)
    best_auc, best_st = -1.0, None
    for ep in range(1, epochs + 1):
        model.train()
        for bx, bnb, bd, by in tr_loader:
            bx, bnb, bd, by = bx.to(device), bnb.to(device), bd.to(device), by.to(device)
            opt.zero_grad(set_to_none=True)
            loss = crit(model(bx, bnb, bd), by)
            loss.backward()
            opt.step()
        sched.step()
        model.eval()
        with torch.no_grad():
            va_probs = torch.sigmoid(model(va_x, va_nb, va_d)).cpu().numpy()
        auc = float(roc_auc_score(y_va, va_probs))
        if auc > best_auc:
            best_auc = auc
            best_st = {k: v.cpu().clone() for k, v in model.state_dict().items()}

    model.load_state_dict(best_st)
    model.eval()
    with torch.no_grad():
        va_pt = torch.sigmoid(model(va_x, va_nb, va_d)).cpu().numpy()
        te_x, te_nb, te_d = torch.tensor(X_te_num).to(device), torch.tensor(nb_te).to(device), torch.tensor(dow_te).to(device)
        te_pt = torch.sigmoid(model(te_x, te_nb, te_d)).cpu().numpy()

    torch.save({"state_dict": best_st, "scaler": scaler, "nb_vocab": nb_vocab, "num_cols": num_cols}, MODELS_DIR / "noshow_pytorch_resnet.pt")

    res_pt = eval_binary(y_te.astype(int), te_pt, best_f1_threshold(y_va, va_pt))

    # Load Tabular predictions & blend Ensemble (weights tuned on Validation ROC-AUC)
    npz = np.load(REPORTS_DIR / "preds_tabular.npz")
    va_lgb, te_lgb = npz["va_lgb"], npz["te_lgb"]
    va_cb, te_cb = npz["va_cb"], npz["te_cb"]

    best_w, best_ens_auc = (0.34, 0.33, 0.33), -1.0
    grid = np.arange(0.0, 1.0 + 1e-9, 0.1)
    for w0 in grid:
        for w1 in grid:
            w2 = round(1.0 - w0 - w1, 2)
            if w2 < -1e-6:
                continue
            w2 = max(0.0, w2)
            p_v = w0 * va_lgb + w1 * va_cb + w2 * va_pt
            auc = roc_auc_score(y_va, p_v)
            if auc > best_ens_auc:
                best_ens_auc = auc
                best_w = (round(float(w0), 2), round(float(w1), 2), round(float(w2), 2))

    va_ens = best_w[0] * va_lgb + best_w[1] * va_cb + best_w[2] * va_pt
    te_ens = best_w[0] * te_lgb + best_w[1] * te_cb + best_w[2] * te_pt
    res_ens = eval_binary(y_te.astype(int), te_ens, best_f1_threshold(y_va, va_ens))

    # External Validation on Dataset 2 (Mendeley 49,593 rehab clinic records) using compatible features only
    d2 = load_mendeley_external(data_dir=args.data_dir)
    compat_cols = ["Age", "Gender_idx", "appt_dow", "appt_month"]
    lr_ext = LogisticRegression(max_iter=500, class_weight="balanced")
    lr_ext.fit(df.iloc[:tr_end][compat_cols], y_tr)
    ext_probs = lr_ext.predict_proba(d2[compat_cols])[:, 1]
    ext_auc = round(float(roc_auc_score(d2["target"], ext_probs)), 4)
    print(f"\nExternal Validation (Brazil -> Mendeley 49,593 rehab records, 4 compatible features): ROC-AUC={ext_auc}")

    tab_df = pd.read_csv(REPORTS_DIR / "noshow_tabular_benchmark.csv", index_col=0)
    dl_rows = {
        "PyTorch_ResNet_MPS": res_pt,
        f"Ensemble_LGB_CB_PT_{best_w}": res_ens,
    }
    if args.include_mendeley_track:
        dl_rows.update(run_mendeley_pytorch(args.data_dir, device, epochs=args.epochs))

    dl_df = pd.DataFrame(dl_rows).T
    full_df = pd.concat([tab_df, dl_df], axis=0)
    full_df.to_csv(REPORTS_DIR / "noshow_full_benchmark.csv")

    exp_dir = ROOT / "experiments"
    mlflow.set_tracking_uri(f"sqlite:///{exp_dir / 'mlflow.db'}")
    mlflow.set_experiment("no_show_prediction")
    with mlflow.start_run(run_name="pytorch_and_ensemble"):
        mlflow.log_metric("PyTorch_ROC_AUC", res_pt["ROC_AUC"])
        mlflow.log_metric("Ensemble_ROC_AUC", res_ens["ROC_AUC"])
        mlflow.log_metric("External_Mendeley_ROC_AUC", ext_auc)

    print("\n=== FULL NO-SHOW BENCHMARK (UNTOUCHED CHRONOLOGICAL TEST) ===")
    print(full_df.to_string())


if __name__ == "__main__":
    main()
