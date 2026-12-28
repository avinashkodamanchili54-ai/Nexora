"""PyTorch TabularResNet with Entity Embeddings + AMP/GradScaler training loop
and Validation-optimized Calibrated Ensemble across LightGBM, CatBoost, XGBoost, and Neural.
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from typing import Dict, List, Tuple

import joblib
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from scipy.optimize import minimize
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from torch.utils.data import DataLoader, TensorDataset

from eda_and_cleaning import save_json
from metrics_readmission import evaluate_predictions, evaluate_subgroups, find_optimal_f1_threshold


def set_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class GatedResidualBlock(nn.Module):
    """Residual tabular block with LayerNorm, SiLU, Dropout, and GLU-style feature gating."""

    def __init__(self, dim: int, dropout: float = 0.25) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.fc1 = nn.Linear(dim, dim * 2)
        self.drop = nn.Dropout(dropout)
        self.fc2 = nn.Linear(dim, dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.norm(x)
        val, gate = self.fc1(h).chunk(2, dim=-1)
        h = val * torch.sigmoid(gate)
        h = self.drop(h)
        h = self.fc2(h)
        return x + h


class TabularResNetReadmit(nn.Module):
    """Deep tabular architecture combining Entity Embeddings and Gated Residual Blocks."""

    def __init__(
        self,
        num_features: int,
        cat_cardinalities: List[int],
        hidden_dim: int = 192,
        num_blocks: int = 3,
        dropout: float = 0.25,
    ) -> None:
        super().__init__()
        self.embeddings = nn.ModuleList()
        emb_total_dim = 0
        for card in cat_cardinalities:
            dim = min(24, max(4, (card + 1) // 2))
            self.embeddings.append(nn.Embedding(card, dim))
            emb_total_dim += dim

        in_dim = num_features + emb_total_dim
        self.input_layer = nn.Sequential(
            nn.LayerNorm(in_dim),
            nn.Linear(in_dim, hidden_dim),
            nn.SiLU(),
            nn.Dropout(dropout * 0.5),
        )
        self.blocks = nn.ModuleList(
            [GatedResidualBlock(hidden_dim, dropout=dropout) for _ in range(num_blocks)]
        )
        self.head = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, x_num: torch.Tensor, x_cat: torch.Tensor) -> torch.Tensor:
        embs = [emb(x_cat[:, i]) for i, emb in enumerate(self.embeddings)]
        x = torch.cat([x_num, *embs], dim=-1)
        h = self.input_layer(x)
        for blk in self.blocks:
            h = blk(h)
        return self.head(h).squeeze(-1)


@torch.no_grad()
def predict_probs(
    model: nn.Module, loader: DataLoader, device: torch.device
) -> np.ndarray:
    model.eval()
    preds = []
    for xb_num, xb_cat, _ in loader:
        xb_num = xb_num.to(device, non_blocking=True)
        xb_cat = xb_cat.to(device, non_blocking=True)
        logits = model(xb_num, xb_cat)
        preds.append(torch.sigmoid(logits).cpu().numpy())
    return np.concatenate(preds, axis=0)


def optimize_ensemble_weights(
    val_probs: np.ndarray, y_va: np.ndarray
) -> np.ndarray:
    """Find non-negative simplex weights maximizing Validation (0.5*AUROC + 0.5*AUPRC)."""
    m = val_probs.shape[0]
    init = np.ones(m) / m

    def loss_fn(w: np.ndarray) -> float:
        w_pos = np.maximum(w, 0.0)
        if w_pos.sum() <= 1e-8:
            return 1.0
        w_norm = w_pos / w_pos.sum()
        blend = np.dot(w_norm, val_probs)
        auroc = roc_auc_score(y_va, blend)
        auprc = average_precision_score(y_va, blend)
        return -(0.5 * auroc + 0.5 * auprc)

    # Coarse random Dirichlet search + Nelder-Mead polish (robust for non-smooth rank metrics)
    rng = np.random.default_rng(42)
    best_w = init
    best_val = loss_fn(best_w)
    for _ in range(1500):
        cand = rng.dirichlet(np.ones(m))
        val = loss_fn(cand)
        if val < best_val:
            best_val = val
            best_w = cand

    res = minimize(loss_fn, best_w, method="Nelder-Mead")
    w_opt = np.maximum(res.x, 0.0)
    w_opt = w_opt / np.maximum(w_opt.sum(), 1e-8)
    return w_opt


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    set_seed(args.seed)
    root = Path(__file__).resolve().parent.parent
    proc_dir = root / "data" / "processed"
    models_dir = root / "models"
    reports_dir = root / "reports"

    npz = np.load(proc_dir / "nn_tensors.npz")
    x_tr_num, x_tr_cat, y_tr = npz["x_tr_num"], npz["x_tr_cat"], npz["y_tr"].astype(np.float32)
    x_va_num, x_va_cat, y_va = npz["x_va_num"], npz["x_va_cat"], npz["y_va"].astype(np.float32)
    x_te_num, x_te_cat, y_te = npz["x_te_num"], npz["x_te_cat"], npz["y_te"].astype(np.float32)
    cat_cards = npz["cat_cardinalities"].tolist()

    tr_ds = TensorDataset(torch.from_numpy(x_tr_num), torch.from_numpy(x_tr_cat), torch.from_numpy(y_tr))
    va_ds = TensorDataset(torch.from_numpy(x_va_num), torch.from_numpy(x_va_cat), torch.from_numpy(y_va))
    te_ds = TensorDataset(torch.from_numpy(x_te_num), torch.from_numpy(x_te_cat), torch.from_numpy(y_te))

    tr_loader = DataLoader(tr_ds, batch_size=args.batch_size, shuffle=True, drop_last=False)
    va_loader = DataLoader(va_ds, batch_size=1024, shuffle=False)
    te_loader = DataLoader(te_ds, batch_size=1024, shuffle=False)

    if torch.cuda.is_available():
        device = torch.device("cuda")
    elif getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
        device = torch.device("mps")
    else:
        device = torch.device("cpu")
    print(f"Training TabularResNetReadmit on device={device} | num_features={x_tr_num.shape[1]} | cat_cols={len(cat_cards)}")

    model = TabularResNetReadmit(
        num_features=x_tr_num.shape[1],
        cat_cardinalities=cat_cards,
        hidden_dim=192,
        num_blocks=3,
        dropout=0.25,
    ).to(device)

    pos = max(float(y_tr.sum()), 1.0)
    neg = max(float(len(y_tr) - pos), 1.0)
    pos_weight = torch.tensor([min(neg / pos, 10.0)], dtype=torch.float32, device=device)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=1e-5)

    use_amp = device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    best_score = -1.0
    best_state = None
    patience = 6
    no_improve = 0

    for epoch in range(1, args.epochs + 1):
        model.train()
        tr_loss_sum = 0.0
        n_seen = 0
        for xb_num, xb_cat, yb in tr_loader:
            xb_num = xb_num.to(device, non_blocking=True)
            xb_cat = xb_cat.to(device, non_blocking=True)
            yb = yb.to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=use_amp):
                logits = model(xb_num, xb_cat)
                loss = criterion(logits, yb)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            scaler.step(optimizer)
            scaler.update()

            tr_loss_sum += float(loss.item()) * len(yb)
            n_seen += len(yb)

        scheduler.step()
        va_probs = predict_probs(model, va_loader, device)
        va_auroc = float(roc_auc_score(y_va, va_probs))
        va_auprc = float(average_precision_score(y_va, va_probs))
        combo = 0.5 * va_auroc + 0.5 * va_auprc
        print(
            f"Epoch {epoch:02d}/{args.epochs:02d} | tr_loss={tr_loss_sum / n_seen:.4f} | "
            f"val_AUROC={va_auroc:.4f} | val_AUPRC={va_auprc:.4f}"
        )

        if combo > best_score:
            best_score = combo
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            no_improve = 0
        else:
            no_improve += 1
            if no_improve >= patience:
                print(f"Early stopping triggered at epoch {epoch}.")
                break

    assert best_state is not None
    model.load_state_dict(best_state)
    torch.save(
        {
            "state_dict": best_state,
            "num_features": int(x_tr_num.shape[1]),
            "cat_cardinalities": cat_cards,
            "hidden_dim": 192,
            "num_blocks": 3,
            "dropout": 0.25,
        },
        models_dir / "tabular_resnet_readmit.pt",
    )

    nn_raw_va = predict_probs(model, va_loader, device)
    nn_raw_te = predict_probs(model, te_loader, device)

    cal_nn = IsotonicRegression(out_of_bounds="clip").fit(nn_raw_va, y_va)
    nn_va = np.clip(cal_nn.predict(nn_raw_va), 1e-6, 1.0 - 1e-6)
    nn_te = np.clip(cal_nn.predict(nn_raw_te), 1e-6, 1.0 - 1e-6)
    joblib.dump(cal_nn, models_dir / "calibrator_nn.joblib")

    nn_thr = find_optimal_f1_threshold(y_va, nn_va)
    nn_te_metrics = evaluate_predictions(y_te, nn_te, threshold=nn_thr)
    nn_va_metrics = evaluate_predictions(y_va, nn_va, threshold=nn_thr)
    nn_row = {
        "model": "PyTorch_TabularResNet",
        "val_auroc": nn_va_metrics["auroc"],
        "val_auprc": nn_va_metrics["auprc"],
        **{f"test_{k}": v for k, v in nn_te_metrics.items()},
    }

    # Combine with LightGBM, CatBoost, XGBoost
    gbdt_preds = np.load(proc_dir / "preds_gbdt.npz")
    val_stack = np.vstack([gbdt_preds["lgb_va"], gbdt_preds["cat_va"], gbdt_preds["xgb_va"], nn_va])
    test_stack = np.vstack([gbdt_preds["lgb_te"], gbdt_preds["cat_te"], gbdt_preds["xgb_te"], nn_te])

    weights = optimize_ensemble_weights(val_stack, y_va)
    ens_raw_va = np.dot(weights, val_stack)
    ens_raw_te = np.dot(weights, test_stack)
    cal_ens = IsotonicRegression(out_of_bounds="clip").fit(ens_raw_va, y_va)
    ens_va = np.clip(cal_ens.predict(ens_raw_va), 1e-6, 1.0 - 1e-6)
    ens_te = np.clip(cal_ens.predict(ens_raw_te), 1e-6, 1.0 - 1e-6)
    joblib.dump(cal_ens, models_dir / "calibrator_ensemble.joblib")

    ens_thr = find_optimal_f1_threshold(y_va, ens_va)
    ens_te_metrics = evaluate_predictions(y_te, ens_te, threshold=ens_thr)
    ens_va_metrics = evaluate_predictions(y_va, ens_va, threshold=ens_thr)
    ens_row = {
        "model": "Calibrated_Ensemble",
        "val_auroc": ens_va_metrics["auroc"],
        "val_auprc": ens_va_metrics["auprc"],
        **{f"test_{k}": v for k, v in ens_te_metrics.items()},
    }

    weight_dict = {
        "LightGBM": round(float(weights[0]), 4),
        "CatBoost": round(float(weights[1]), 4),
        "XGBoost": round(float(weights[2]), 4),
        "PyTorch_TabularResNet": round(float(weights[3]), 4),
        "recommended_threshold": round(float(ens_thr), 4),
    }
    save_json(weight_dict, models_dir / "ensemble_config.json")
    print(f"Optimized Ensemble Weights (Validation): {weight_dict}")

    # Merge into unified benchmark CSV
    gbdt_df = pd.read_csv(reports_dir / "gbdt_benchmark.csv")
    full_df = pd.concat([gbdt_df, pd.DataFrame([nn_row, ens_row])], ignore_index=True)
    full_df.to_csv(reports_dir / "readmission_benchmark.csv", index=False)
    print("\n=== Full Track A Benchmark (Untouched Test Set) ===")
    print(full_df.to_string(index=False))

    # Subgroup fairness for Ensemble
    test_meta = pd.read_parquet(proc_dir / "test_meta.parquet")
    sg_ens = evaluate_subgroups(test_meta, y_te.astype(np.int64), ens_te)
    pd.DataFrame(sg_ens).to_csv(reports_dir / "subgroup_fairness_ensemble.csv", index=False)


if __name__ == "__main__":
    main()
