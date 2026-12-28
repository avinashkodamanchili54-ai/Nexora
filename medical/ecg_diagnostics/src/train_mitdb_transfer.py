"""Benchmark From-Scratch vs. Two-Stage PTB-XL Transfer Learning on MIT-BIH (DS1 -> DS2)."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.model_selection import GroupShuffleSplit
from torch.utils.data import DataLoader, TensorDataset

from eda_and_cleaning import (
    AAMI_CLASSES,
    MITDB_DS1,
    MITDB_DS2,
    TrainWaveformNormalizer,
    load_mitdb_beats,
    resolve_mitdb_dir,
)
from metrics_ecg import evaluate_multiclass
from models_ecg import BeatTransferNet
from train_ptbxl import get_device, seed_everything


@torch.no_grad()
def predict_multiclass(model: nn.Module, loader: DataLoader, device: torch.device) -> np.ndarray:
    model.eval()
    probs = []
    for xb, _ in loader:
        xb = xb.to(device, non_blocking=True)
        logits = model(xb)
        probs.append(torch.softmax(logits, dim=-1).cpu().numpy())
    return np.concatenate(probs, axis=0)


def _train_epochs(
    model: nn.Module,
    tr_loader: DataLoader,
    va_loader: DataLoader,
    y_va: np.ndarray,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    epochs: int,
    device: torch.device,
    tag: str,
) -> dict:
    use_amp = device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    best_f1 = -1.0
    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    for ep in range(1, epochs + 1):
        model.train()
        loss_sum, seen = 0.0, 0
        for xb, yb in tr_loader:
            xb = xb.to(device, non_blocking=True)
            yb = yb.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=use_amp):
                logits = model(xb)
                loss = criterion(logits, yb)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            scaler.step(optimizer)
            scaler.update()
            loss_sum += float(loss.item()) * len(yb)
            seen += len(yb)

        va_p = predict_multiclass(model, va_loader, device)
        va_sum, _ = evaluate_multiclass(y_va, va_p, AAMI_CLASSES)
        print(f"[{tag}] Epoch {ep:02d}/{epochs:02d} | tr_loss={loss_sum / seen:.4f} | val_macro_F1={va_sum['macro_f1']:.4f}")
        if va_sum["macro_f1"] > best_f1:
            best_f1 = va_sum["macro_f1"]
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    return best_state


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs-stage1", type=int, default=4)
    parser.add_argument("--epochs-stage2", type=int, default=12)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--max-beats-per-record", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    seed_everything(args.seed)
    root = Path(__file__).resolve().parent.parent
    models_dir = root / "models"
    reports_dir = root / "reports"
    mit_dir = resolve_mitdb_dir()

    print("[1/3] Loading MIT-BIH inter-patient DS1 (Train/Val) and DS2 (Untouched Test)...")
    X_ds1, y_ds1, g_ds1 = load_mitdb_beats(mit_dir, MITDB_DS1, max_beats_per_record=args.max_beats_per_record)
    X_te, y_te, _ = load_mitdb_beats(mit_dir, MITDB_DS2, max_beats_per_record=args.max_beats_per_record)

    gss = GroupShuffleSplit(n_splits=1, test_size=0.20, random_state=args.seed)
    tr_idx, va_idx = next(gss.split(X_ds1, y_ds1, g_ds1))
    assert set(g_ds1[tr_idx]).isdisjoint(set(g_ds1[va_idx]))

    X_tr, y_tr = X_ds1[tr_idx], y_ds1[tr_idx]
    X_va, y_va = X_ds1[va_idx], y_ds1[va_idx]

    norm = TrainWaveformNormalizer().fit(X_tr)
    X_tr_n = norm.transform(X_tr)
    X_va_n = norm.transform(X_va)
    X_te_n = norm.transform(X_te)

    device = get_device()
    pin = device.type == "cuda"
    tr_loader = DataLoader(TensorDataset(torch.from_numpy(X_tr_n), torch.from_numpy(y_tr)), batch_size=args.batch_size, shuffle=True, pin_memory=pin)
    va_loader = DataLoader(TensorDataset(torch.from_numpy(X_va_n), torch.from_numpy(y_va)), batch_size=512, shuffle=False, pin_memory=pin)
    te_loader = DataLoader(TensorDataset(torch.from_numpy(X_te_n), torch.from_numpy(y_te)), batch_size=512, shuffle=False, pin_memory=pin)

    # Inverse-sqrt class weighting for rare AAMI classes (S, F, Q)
    counts = np.bincount(y_tr, minlength=len(AAMI_CLASSES)).astype(np.float32)
    weights = np.sqrt(np.maximum(counts.max(), 1.0) / np.maximum(counts, 1.0))
    weights = np.clip(weights, 1.0, 10.0)
    criterion = nn.CrossEntropyLoss(weight=torch.tensor(weights, dtype=torch.float32, device=device))

    results = []

    # Model A: From Scratch
    print("[2/3] Training MIT-BIH BeatTransferNet FROM SCRATCH...")
    scratch_model = BeatTransferNet(num_classes=len(AAMI_CLASSES)).to(device)
    total_epochs = args.epochs_stage1 + args.epochs_stage2
    opt_s = torch.optim.AdamW(scratch_model.parameters(), lr=5e-4, weight_decay=1e-4)
    best_s = _train_epochs(scratch_model, tr_loader, va_loader, y_va, criterion, opt_s, total_epochs, device, "MITDB_FromScratch")
    scratch_model.load_state_dict(best_s)
    te_s, _ = evaluate_multiclass(y_te, predict_multiclass(scratch_model, te_loader, device), AAMI_CLASSES)
    results.append({"model": "MITDB_FromScratch", **te_s})

    # Model B: Two-Stage Transfer Learning from PTB-XL
    ptb_ckpt = models_dir / "xresnet1d50_se_ptbxl.pt"
    if ptb_ckpt.exists():
        print("[3/3] Training MIT-BIH Two-Stage TRANSFER LEARNING from PTB-XL XResNet1D50_SE...")
        tl_model = BeatTransferNet(num_classes=len(AAMI_CLASSES))
        tl_model.load_ptbxl_backbone(str(ptb_ckpt))
        tl_model.to(device)

        # Stage 1: Frozen PTB-XL backbone, train 2->12 lead adapter + classifier head
        tl_model.set_backbone_trainable(False)
        opt_tl1 = torch.optim.AdamW(
            [p for p in tl_model.parameters() if p.requires_grad], lr=1e-3, weight_decay=1e-4
        )
        s1_state = _train_epochs(tl_model, tr_loader, va_loader, y_va, criterion, opt_tl1, args.epochs_stage1, device, "MITDB_TL_Stage1")
        tl_model.load_state_dict(s1_state)

        # Stage 2: Unfreeze full network with discriminative LR
        tl_model.set_backbone_trainable(True)
        backbone_params = [p for n, p in tl_model.backbone.named_parameters() if not n.startswith("head.")]
        head_params = list(tl_model.lead_adapter.parameters()) + list(tl_model.backbone.head.parameters())
        opt_tl2 = torch.optim.AdamW(
            [{"params": backbone_params, "lr": 1e-4}, {"params": head_params, "lr": 5e-4}],
            weight_decay=1e-4,
        )
        s2_state = _train_epochs(tl_model, tr_loader, va_loader, y_va, criterion, opt_tl2, args.epochs_stage2, device, "MITDB_TL_Stage2")
        tl_model.load_state_dict(s2_state)
        torch.save({"state_dict": s2_state, "mean": norm.mean_, "std": norm.std_}, models_dir / "mitdb_transfer_best.pt")

        te_tl, _ = evaluate_multiclass(y_te, predict_multiclass(tl_model, te_loader, device), AAMI_CLASSES)
        results.append({"model": "MITDB_TwoStage_Transfer_PTBXL", **te_tl})

    df_res = pd.DataFrame(results)
    df_res.to_csv(reports_dir / "mitdb_transfer_benchmark.csv", index=False)
    print("\n=== MIT-BIH DS2 Untouched Inter-Patient Benchmark ===")
    print(df_res.to_string(index=False))


if __name__ == "__main__":
    main()
