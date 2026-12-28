"""Train LightGBM baseline, PyTorch XResNet1D50_SE, ECG_CNN_BiGRU_Attn,
and a Validation-optimized Hybrid Ensemble on PTB-XL (Folds 1-8 Train, 9 Val, 10 Test).
"""

from __future__ import annotations

import argparse
import os
import random
from pathlib import Path
from typing import Dict, List, Tuple

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from scipy.optimize import minimize
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import roc_auc_score
from sklearn.multiclass import OneVsRestClassifier
from torch.utils.data import DataLoader, TensorDataset

from eda_and_cleaning import (
    SUPERCLASSES,
    TrainMetadataCleaner,
    TrainWaveformNormalizer,
    compute_ptbxl_train_eda,
    load_ptbxl_metadata,
    load_ptbxl_waveforms,
    resolve_ptbxl_dir,
    save_json,
    split_ptbxl_official,
)
from features_ecg import TrainTabularScaler, extract_ecg_features
from metrics_ecg import evaluate_multilabel, evaluate_ptbxl_subgroups, tune_multilabel_thresholds
from models_ecg import ECG_CNN_BiGRU_Attn, XResNet1D50_SE


def seed_everything(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_device(prefer_mps: bool = False) -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if prefer_mps and getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


@torch.no_grad()
def predict_dl(model: nn.Module, loader: DataLoader, device: torch.device) -> np.ndarray:
    model.eval()
    preds: List[np.ndarray] = []
    for xb_w, xb_m, _ in loader:
        xb_w = xb_w.to(device, non_blocking=True)
        xb_m = xb_m.to(device, non_blocking=True)
        logits = model(xb_w, xb_m)
        preds.append(torch.sigmoid(logits).cpu().numpy())
    return np.concatenate(preds, axis=0)


def train_pytorch_ecg_model(
    name: str,
    model: nn.Module,
    tr_loader: DataLoader,
    va_loader: DataLoader,
    y_tr: np.ndarray,
    y_va: np.ndarray,
    epochs: int,
    lr: float,
    device: torch.device,
    ckpt_path: Path,
) -> Tuple[nn.Module, np.ndarray]:
    model.to(device)
    pos = np.maximum(y_tr.sum(axis=0), 1.0)
    neg = np.maximum(len(y_tr) - pos, 1.0)
    pos_weight = torch.tensor(np.clip(neg / pos, 1.0, 12.0), dtype=torch.float32, device=device)

    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(epochs, 1), eta_min=1e-5)

    use_amp = device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    best_auc = -1.0
    best_state = None
    no_imp = 0
    patience = 6

    for epoch in range(1, epochs + 1):
        model.train()
        loss_sum = 0.0
        n_seen = 0
        for xb_w, xb_m, yb in tr_loader:
            xb_w = xb_w.to(device, non_blocking=True)
            xb_m = xb_m.to(device, non_blocking=True)
            yb = yb.to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=use_amp):
                logits = model(xb_w, xb_m)
                loss = criterion(logits, yb)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            scaler.step(optimizer)
            scaler.update()

            loss_sum += float(loss.item()) * len(yb)
            n_seen += len(yb)

        scheduler.step()
        va_probs = predict_dl(model, va_loader, device)
        cls_aucs = [
            float(roc_auc_score(y_va[:, c], va_probs[:, c]))
            for c in range(y_va.shape[1])
            if len(np.unique(y_va[:, c])) > 1
        ]
        val_auc = float(np.mean(cls_aucs)) if cls_aucs else 0.0
        print(f"[{name}] Epoch {epoch:02d}/{epochs:02d} | tr_loss={loss_sum / n_seen:.4f} | val_macro_AUROC={val_auc:.4f}")

        if val_auc > best_auc:
            best_auc = val_auc
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            no_imp = 0
        else:
            no_imp += 1
            if no_imp >= patience:
                print(f"[{name}] Early stopping at epoch {epoch}.")
                break

    assert best_state is not None
    model.load_state_dict(best_state)
    torch.save({"state_dict": best_state}, ckpt_path)
    return model, predict_dl(model, va_loader, device)


def calibrate_multilabel(
    raw_va: np.ndarray, y_va: np.ndarray, raw_te: np.ndarray
) -> Tuple[np.ndarray, np.ndarray, List[IsotonicRegression]]:
    n_cls = y_va.shape[1]
    cal_va = np.zeros_like(raw_va, dtype=np.float32)
    cal_te = np.zeros_like(raw_te, dtype=np.float32)
    cals: List[IsotonicRegression] = []
    for c in range(n_cls):
        ir = IsotonicRegression(out_of_bounds="clip")
        ir.fit(raw_va[:, c], y_va[:, c])
        cal_va[:, c] = np.clip(ir.predict(raw_va[:, c]), 1e-6, 1.0 - 1e-6)
        cal_te[:, c] = np.clip(ir.predict(raw_te[:, c]), 1e-6, 1.0 - 1e-6)
        cals.append(ir)
    return cal_va, cal_te, cals


def optimize_ensemble_weights(val_preds: List[np.ndarray], y_va: np.ndarray) -> np.ndarray:
    m = len(val_preds)
    stack = np.stack(val_preds, axis=0)  # (M, N, C)

    def obj(w: np.ndarray) -> float:
        wp = np.maximum(w, 0.0)
        if wp.sum() <= 1e-8:
            return 1.0
        wn = wp / wp.sum()
        blend = np.tensordot(wn, stack, axes=(0, 0))
        aucs = [
            roc_auc_score(y_va[:, c], blend[:, c])
            for c in range(y_va.shape[1])
            if len(np.unique(y_va[:, c])) > 1
        ]
        return -float(np.mean(aucs)) if aucs else 0.0

    rng = np.random.default_rng(42)
    best_w = np.ones(m) / m
    best_val = obj(best_w)
    for _ in range(500):
        cand = rng.dirichlet(np.ones(m))
        val = obj(cand)
        if val < best_val:
            best_val = val
            best_w = cand
    res = minimize(obj, best_w, method="Nelder-Mead")
    w_opt = np.maximum(res.x, 0.0)
    return w_opt / np.maximum(w_opt.sum(), 1e-8)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--hr-500hz", action="store_true")
    parser.add_argument("--limit", type=int, default=0, help="0 = full PTB-XL dataset")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    seed_everything(args.seed)
    root = Path(__file__).resolve().parent.parent
    models_dir = root / "models"
    reports_dir = root / "reports"
    models_dir.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)

    ptb_dir = resolve_ptbxl_dir()
    fs = 500.0 if args.hr_500hz else 100.0

    print("[1/5] Loading PTB-XL metadata & enforcing official patient-stratified folds (1-8/9/10)...")
    df_meta, y_all, stats = load_ptbxl_metadata(ptb_dir)
    (df_tr, y_tr), (df_va, y_va), (df_te, y_te) = split_ptbxl_official(df_meta, y_all)

    if args.limit and args.limit > 0:
        n_tr = max(int(args.limit * 0.7), 60)
        n_va = max(int(args.limit * 0.15), 20)
        n_te = max(int(args.limit * 0.15), 20)
        df_tr, y_tr = df_tr.iloc[:n_tr], y_tr[:n_tr]
        df_va, y_va = df_va.iloc[:n_va], y_va[:n_va]
        df_te, y_te = df_te.iloc[:n_te], y_te[:n_te]

    save_json(compute_ptbxl_train_eda(df_tr, y_tr, stats), reports_dir / "eda_summary.json")

    meta_cleaner = TrainMetadataCleaner().fit(df_tr)
    df_tr_c = meta_cleaner.transform(df_tr)
    df_va_c = meta_cleaner.transform(df_va)
    df_te_c = meta_cleaner.transform(df_te)

    print(f"[2/5] Loading & bandpass-filtering waveforms (fs={fs} Hz)...")
    X_tr_w, _ = load_ptbxl_waveforms(df_tr_c, ptb_dir, use_hr=args.hr_500hz)
    X_va_w, _ = load_ptbxl_waveforms(df_va_c, ptb_dir, use_hr=args.hr_500hz)
    X_te_w, _ = load_ptbxl_waveforms(df_te_c, ptb_dir, use_hr=args.hr_500hz)

    print("[3/5] Extracting hybrid spectral/HRV/lead-ratio features & fitting Train-only scalers...")
    feat_tr_df = extract_ecg_features(X_tr_w, df_tr_c, fs=fs)
    feat_va_df = extract_ecg_features(X_va_w, df_va_c, fs=fs)
    feat_te_df = extract_ecg_features(X_te_w, df_te_c, fs=fs)

    tab_scaler = TrainTabularScaler().fit(feat_tr_df)
    X_tr_m = tab_scaler.transform(feat_tr_df)
    X_va_m = tab_scaler.transform(feat_va_df)
    X_te_m = tab_scaler.transform(feat_te_df)

    wave_norm = TrainWaveformNormalizer().fit(X_tr_w)
    X_tr_wn = wave_norm.transform(X_tr_w)
    X_va_wn = wave_norm.transform(X_va_w)
    X_te_wn = wave_norm.transform(X_te_w)

    # 1. LightGBM OvR Baseline on Engineered Features
    print("[4/5] Training LightGBM Hybrid-Feature Baseline...")
    lgb_base = lgb.LGBMClassifier(
        n_estimators=400,
        learning_rate=0.04,
        num_leaves=31,
        subsample=0.8,
        colsample_bytree=0.8,
        class_weight="balanced",
        random_state=args.seed,
        n_jobs=1,
        verbose=-1,
    )
    lgb_ovr = OneVsRestClassifier(lgb_base)
    lgb_ovr.fit(X_tr_m, y_tr.astype(np.int64))
    lgb_raw_va = lgb_ovr.predict_proba(X_va_m)
    lgb_raw_te = lgb_ovr.predict_proba(X_te_m)
    lgb_va, lgb_te, lgb_cals = calibrate_multilabel(lgb_raw_va, y_va, lgb_raw_te)

    # 2. PyTorch Models (XResNet1D50_SE & ECG_CNN_BiGRU_Attn)
    device = get_device()
    print(f"[5/5] Training PyTorch XResNet1D50_SE & ECG_CNN_BiGRU_Attn on device={device}...")
    tr_ds = TensorDataset(torch.from_numpy(X_tr_wn), torch.from_numpy(X_tr_m), torch.from_numpy(y_tr))
    va_ds = TensorDataset(torch.from_numpy(X_va_wn), torch.from_numpy(X_va_m), torch.from_numpy(y_va))
    te_ds = TensorDataset(torch.from_numpy(X_te_wn), torch.from_numpy(X_te_m), torch.from_numpy(y_te))

    pin = device.type == "cuda"
    tr_loader = DataLoader(tr_ds, batch_size=args.batch_size, shuffle=True, pin_memory=pin)
    va_loader = DataLoader(va_ds, batch_size=args.batch_size * 2, shuffle=False, pin_memory=pin)
    te_loader = DataLoader(te_ds, batch_size=args.batch_size * 2, shuffle=False, pin_memory=pin)

    meta_dim = X_tr_m.shape[1]
    res_model = XResNet1D50_SE(in_channels=12, num_classes=len(SUPERCLASSES), meta_dim=meta_dim)
    res_model, res_raw_va = train_pytorch_ecg_model(
        "XResNet1D50_SE", res_model, tr_loader, va_loader, y_tr, y_va,
        args.epochs, args.lr, device, models_dir / "xresnet1d50_se_ptbxl.pt",
    )
    res_raw_te = predict_dl(res_model, te_loader, device)
    res_va, res_te, res_cals = calibrate_multilabel(res_raw_va, y_va, res_raw_te)

    gru_model = ECG_CNN_BiGRU_Attn(in_channels=12, num_classes=len(SUPERCLASSES), meta_dim=meta_dim)
    gru_model, gru_raw_va = train_pytorch_ecg_model(
        "ECG_CNN_BiGRU_Attn", gru_model, tr_loader, va_loader, y_tr, y_va,
        args.epochs, args.lr, device, models_dir / "cnn_bigru_ptbxl.pt",
    )
    gru_raw_te = predict_dl(gru_model, te_loader, device)
    gru_va, gru_te, gru_cals = calibrate_multilabel(gru_raw_va, y_va, gru_raw_te)

    # Validation-Optimized Hybrid Ensemble
    weights = optimize_ensemble_weights([lgb_va, res_va, gru_va], y_va)
    ens_va = weights[0] * lgb_va + weights[1] * res_va + weights[2] * gru_va
    ens_te = weights[0] * lgb_te + weights[1] * res_te + weights[2] * gru_te

    rows = []
    for mname, p_va, p_te in [
        ("LightGBM_ECG_Features", lgb_va, lgb_te),
        ("PyTorch_XResNet1D50_SE", res_va, res_te),
        ("PyTorch_ECG_CNN_BiGRU_Attn", gru_va, gru_te),
        ("Hybrid_Ensemble", ens_va, ens_te),
    ]:
        thrs = tune_multilabel_thresholds(y_va, p_va)
        va_sum, _ = evaluate_multilabel(y_va, p_va, SUPERCLASSES, thrs)
        te_sum, per_cls = evaluate_multilabel(y_te, p_te, SUPERCLASSES, thrs)
        rows.append(
            {
                "model": mname,
                "val_macro_auroc": va_sum["macro_auroc"],
                "val_macro_auprc": va_sum["macro_auprc"],
                "test_macro_auroc": te_sum["macro_auroc"],
                "test_macro_auprc": te_sum["macro_auprc"],
                "test_mean_brier": te_sum["mean_brier"],
                "test_macro_f1": te_sum["macro_f1"],
            }
        )
        if mname == "Hybrid_Ensemble":
            pd.DataFrame(per_cls).to_csv(reports_dir / "ptbxl_per_class_ensemble.csv", index=False)
            ens_thrs = thrs

    bench_df = pd.DataFrame(rows)
    bench_df.to_csv(reports_dir / "ptbxl_benchmark.csv", index=False)
    print("\n=== PTB-XL Untouched Fold-10 Test Benchmark ===")
    print(bench_df.to_string(index=False))

    sg_rows = evaluate_ptbxl_subgroups(df_te_c, y_te, ens_te)
    pd.DataFrame(sg_rows).to_csv(reports_dir / "ptbxl_subgroup_fairness.csv", index=False)

    joblib.dump(
        {
            "meta_cleaner": meta_cleaner,
            "tab_scaler": tab_scaler,
            "wave_norm": wave_norm,
            "lgb_ovr": lgb_ovr,
            "lgb_cals": lgb_cals,
            "res_cals": res_cals,
            "gru_cals": gru_cals,
            "meta_dim": meta_dim,
            "fs": fs,
            "ensemble_weights": weights.tolist(),
            "thresholds": ens_thrs.tolist(),
        },
        models_dir / "preproc_ptbxl.joblib",
    )
    save_json(
        {
            "LightGBM_ECG_Features": round(float(weights[0]), 4),
            "PyTorch_XResNet1D50_SE": round(float(weights[1]), 4),
            "PyTorch_ECG_CNN_BiGRU_Attn": round(float(weights[2]), 4),
            "superclasses": list(SUPERCLASSES),
        },
        models_dir / "ensemble_config_ptbxl.json",
    )


if __name__ == "__main__":
    main()
