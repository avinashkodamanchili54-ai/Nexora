"""No-Show v2 PyTorch Training Loop (Canonical AMP + QuantileTransformer + Ensemble)."""

import argparse
from pathlib import Path
import sys
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.amp import GradScaler, autocast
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
from sklearn.preprocessing import QuantileTransformer
import mlflow

ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = ROOT / "models"
REPORTS_DIR = ROOT / "reports"
sys.path.insert(0, str(ROOT / "src"))

from eda_and_cleaning import fit_clean_transform
from features_umcu_v2 import load_brazil_v2, load_mendeley_v2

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


class ResBlock(nn.Module):
    def __init__(self, dim: int, dropout: float = 0.25):
        super().__init__()
        self.block = nn.Sequential(
            nn.LayerNorm(dim), nn.SiLU(), nn.Dropout(dropout), nn.Linear(dim, dim),
            nn.LayerNorm(dim), nn.SiLU(), nn.Dropout(dropout), nn.Linear(dim, dim),
        )

    def forward(self, x):
        return x + self.block(x)


class TabularResNetV2(nn.Module):
    def __init__(self, n_num: int, n_neighbourhoods: int, hidden_dim: int = 256):
        super().__init__()
        self.nb_emb = nn.Embedding(n_neighbourhoods + 1, 16)
        self.dow_emb = nn.Embedding(7, 4)
        self.ltb_emb = nn.Embedding(5, 4)
        in_dim = n_num + 16 + 4 + 4
        self.proj = nn.Linear(in_dim, hidden_dim)
        self.res1 = ResBlock(hidden_dim, dropout=0.25)
        self.res2 = ResBlock(hidden_dim, dropout=0.25)
        self.head = nn.Sequential(nn.LayerNorm(hidden_dim), nn.SiLU(), nn.Linear(hidden_dim, 1))

    def forward(self, x_num, x_nb, x_dow, x_ltb):
        h = torch.cat([x_num, self.nb_emb(x_nb), self.dow_emb(x_dow), self.ltb_emb(x_ltb)], dim=-1)
        h = self.proj(h)
        h = self.res1(h)
        h = self.res2(h)
        return self.head(h).squeeze(-1)


def best_f1_threshold(y_val: np.ndarray, p_val: np.ndarray) -> float:
    best_t, best_f1 = 0.5, -1.0
    for t in np.arange(0.12, 0.75, 0.02):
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


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=str, default=None)
    parser.add_argument("--epochs", type=int, default=30)
    args = parser.parse_args()

    set_seed(SEED)
    device = get_device()
    use_amp = device.type == "cuda"

    df = load_brazil_v2(data_dir=args.data_dir)
    n = len(df)
    tr_end, va_end = int(0.70 * n), int(0.85 * n)
    tr_raw, va_raw, te_raw = df.iloc[:tr_end].copy(), df.iloc[tr_end:va_end].copy(), df.iloc[va_end:].copy()

    winsor_cols = ["Age", "lead_time_days", "nb_day_load", "patient_mean_lead_prior"]
    tr_c, va_c, te_c, _ = fit_clean_transform(tr_raw, va_raw, te_raw, winsor_cols)
    df = pd.concat([tr_c, va_c, te_c], axis=0).reset_index(drop=True)

    global_rate = float(tr_c["target"].mean())
    nb_stats = tr_c.groupby("Neighbourhood")["target"].agg(nb_count="count", nb_sum="sum").reset_index()
    nb_stats["nb_noshow_rate"] = (nb_stats["nb_sum"] + 20.0 * global_rate) / (nb_stats["nb_count"] + 20.0)
    df = df.merge(nb_stats[["Neighbourhood", "nb_noshow_rate", "nb_count"]], on="Neighbourhood", how="left")
    df["nb_noshow_rate"] = df["nb_noshow_rate"].fillna(global_rate)
    df["nb_count"] = df["nb_count"].fillna(0.0)

    nb_vocab = {nb: i + 1 for i, nb in enumerate(sorted(tr_c["Neighbourhood"].unique()))}
    df["nb_idx"] = df["Neighbourhood"].map(nb_vocab).fillna(0).astype(int)

    num_cols = [
        "Age", "Age_was_missing", "age_is_invalid", "young_adult_flag",
        "Gender_idx", "Scholarship", "Hipertension", "Diabetes", "Alcoholism", "Handcap", "has_handcap", "chronic_burden",
        "SMS_received", "sms_x_long_lead", "age_x_lead_log1p",
        "lead_time_days", "lead_time_log1p", "lead_time_negative_artifact", "is_same_day",
        "sched_hour", "appt_month", "appt_dom", "is_weekend", "is_month_start", "is_month_end",
        "sin_dow", "cos_dow", "sin_dom", "cos_dom",
        "patient_appts_same_day", "nb_day_load", "nb_day_load_log1p",
        "prev_no_show", "earlier_appointments", "is_first_appointment", "prev_no_show_perc",
        "last_appt_was_noshow", "prev_noshow_ewm", "prev_show_streak",
        "patient_mean_lead_prior", "lead_time_vs_patient_avg", "same_day_ratio_prior", "days_since_last_appt",
        "nb_noshow_rate", "nb_count",
    ]

    # Fit QuantileTransformer strictly on Train (handles skewed numeric distributions!)
    qt = QuantileTransformer(n_quantiles=1000, output_distribution="normal", random_state=SEED)
    X_tr_num = qt.fit_transform(df.iloc[:tr_end][num_cols].to_numpy(dtype=np.float32))
    X_va_num = qt.transform(df.iloc[tr_end:va_end][num_cols].to_numpy(dtype=np.float32))
    X_te_num = qt.transform(df.iloc[va_end:][num_cols].to_numpy(dtype=np.float32))

    nb_tr, nb_va, nb_te = df.iloc[:tr_end]["nb_idx"].to_numpy(dtype=np.int64), df.iloc[tr_end:va_end]["nb_idx"].to_numpy(dtype=np.int64), df.iloc[va_end:]["nb_idx"].to_numpy(dtype=np.int64)
    dow_tr, dow_va, dow_te = df.iloc[:tr_end]["appt_dow"].to_numpy(dtype=np.int64), df.iloc[tr_end:va_end]["appt_dow"].to_numpy(dtype=np.int64), df.iloc[va_end:]["appt_dow"].to_numpy(dtype=np.int64)
    ltb_tr, ltb_va, ltb_te = df.iloc[:tr_end]["lead_time_bucket"].to_numpy(dtype=np.int64), df.iloc[tr_end:va_end]["lead_time_bucket"].to_numpy(dtype=np.int64), df.iloc[va_end:]["lead_time_bucket"].to_numpy(dtype=np.int64)
    y_tr, y_va, y_te = df.iloc[:tr_end]["target"].to_numpy(dtype=np.float32), df.iloc[tr_end:va_end]["target"].to_numpy(dtype=np.float32), df.iloc[va_end:]["target"].to_numpy(dtype=np.float32)

    tr_loader = DataLoader(
        TensorDataset(torch.tensor(X_tr_num), torch.tensor(nb_tr), torch.tensor(dow_tr), torch.tensor(ltb_tr), torch.tensor(y_tr)),
        batch_size=512, shuffle=True,
    )
    model = TabularResNetV2(n_num=len(num_cols), n_neighbourhoods=len(nb_vocab), hidden_dim=256).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=1.5e-3, weight_decay=2e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)
    scaler = GradScaler(enabled=use_amp)
    crit = nn.BCEWithLogitsLoss()

    va_x, va_nb, va_d, va_l = torch.tensor(X_va_num).to(device), torch.tensor(nb_va).to(device), torch.tensor(dow_va).to(device), torch.tensor(ltb_va).to(device)
    best_auc, best_st = -1.0, None
    for _ in range(1, args.epochs + 1):
        model.train()
        for bx, bnb, bd, bl, by in tr_loader:
            bx, bnb, bd, bl, by = bx.to(device), bnb.to(device), bd.to(device), bl.to(device), by.to(device)
            opt.zero_grad(set_to_none=True)
            with autocast(device_type=device.type, enabled=use_amp):
                loss = crit(model(bx, bnb, bd, bl), by)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
        sched.step()

        model.eval()
        with torch.no_grad():
            va_probs = torch.sigmoid(model(va_x, va_nb, va_d, va_l)).cpu().numpy()
        auc = float(roc_auc_score(y_va, va_probs))
        if auc > best_auc:
            best_auc = auc
            best_st = {k: v.cpu().clone() for k, v in model.state_dict().items()}

    model.load_state_dict(best_st)
    model.eval()
    with torch.no_grad():
        va_pt = torch.sigmoid(model(va_x, va_nb, va_d, va_l)).cpu().numpy()
        te_pt = torch.sigmoid(model(torch.tensor(X_te_num).to(device), torch.tensor(nb_te).to(device), torch.tensor(dow_te).to(device), torch.tensor(ltb_te).to(device))).cpu().numpy()

    torch.save({"state_dict": best_st, "qt": qt, "nb_vocab": nb_vocab, "num_cols": num_cols}, MODELS_DIR / "noshow_v2_pytorch_resnet.pt")
    res_pt = eval_binary(y_te.astype(int), te_pt, best_f1_threshold(y_va, va_pt))

    npz = np.load(REPORTS_DIR / "preds_tabular_v2.npz")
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

    tab_df = pd.read_csv(REPORTS_DIR / "noshow_tabular_v2_benchmark.csv", index_col=0)
    dl_df = pd.DataFrame({"Brazil_v2_PyTorch_ResNet": res_pt, f"Brazil_v2_Ensemble_{best_w}": res_ens}).T
    full_df = pd.concat([tab_df, dl_df], axis=0)
    full_df.to_csv(REPORTS_DIR / "noshow_v2_full_benchmark.csv")

    print("\n=== FULL NO-SHOW v2 BENCHMARK (UNTOUCHED CHRONOLOGICAL TEST) ===")
    print(full_df.to_string())


if __name__ == "__main__":
    main()
