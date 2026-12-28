"""Retrain Top Model #1 (PyTorch ResidualBiGRU) on Train + Val combined (zero test leakage).

Uses the validated 12-epoch budget from early stopping on Val, trains on all
embargoed Train + Val sequences (2014-01-02 -> val_cut), and evaluates on Test.
"""

from pathlib import Path
import sys
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from train_deep_learning_mps import ResidualBiGRUForecaster, build_sequences, ATC_CATEGORIES, DEVICE

SEED = 42
torch.manual_seed(SEED)
np.random.seed(SEED)

MODELS_DIR = ROOT / "models"
REPORTS_DIR = ROOT / "reports"


def main():
    print(f"Training PyTorch ResidualBiGRU on Train+Val combined ({DEVICE})...")
    (X_tr, c_tr, y_tr), (X_va, c_va, y_va), (X_te, c_te, y_te), meta_te, cat_scales = build_sequences()

    X_tv = np.concatenate([X_tr, X_va], axis=0)
    c_tv = np.concatenate([c_tr, c_va], axis=0)
    y_tv = np.concatenate([y_tr, y_va], axis=0)
    print(f"Combined Train+Val sequences: {len(X_tv)} | Untouched Test sequences: {len(X_te)}")

    tv_loader = DataLoader(TensorDataset(torch.tensor(X_tv), torch.tensor(c_tv), torch.tensor(y_tv)), batch_size=128, shuffle=True)
    model = ResidualBiGRUForecaster(n_features=X_tv.shape[2], n_cats=len(ATC_CATEGORIES), hidden_dim=64).to(DEVICE)

    epochs = 12  # Validated from Val early-stopping
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    crit = nn.HuberLoss(delta=1.0)

    for epoch in range(1, epochs + 1):
        model.train()
        tot_loss = 0.0
        for bx, bc, by in tv_loader:
            bx, bc, by = bx.to(DEVICE), bc.to(DEVICE), by.to(DEVICE)
            opt.zero_grad(set_to_none=True)
            loss = crit(model(bx, bc), by)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            tot_loss += float(loss.item()) * len(bx)
        sched.step()
        if epoch in (1, 6, 12):
            print(f"  Epoch {epoch:02d}/{epochs:02d} | Train+Val Loss: {tot_loss/len(X_tv):.4f}")

    model.eval()
    with torch.no_grad():
        te_pred = model(torch.tensor(X_te).to(DEVICE), torch.tensor(c_te).to(DEVICE)).cpu().numpy()

    meta_te["dl_tv_pred_7d"] = np.maximum(0.0, te_pred[:, 0] * meta_te["scale"].values)
    meta_te["dl_tv_pred_28d"] = np.maximum(0.0, te_pred[:, 1] * meta_te["scale"].values)

    w7 = np.abs(meta_te["actual_7d"] - meta_te["dl_tv_pred_7d"]).sum() / meta_te["actual_7d"].sum() * 100.0
    w28 = np.abs(meta_te["actual_28d"] - meta_te["dl_tv_pred_28d"]).sum() / meta_te["actual_28d"].sum() * 100.0
    print(f"PyTorch BiGRU (Train+Val) Untouched Test Accuracy -> 7d: {100-w7:.2f}% | 28d: {100-w28:.2f}%")

    torch.save({"state_dict": {k: v.cpu() for k, v in model.state_dict().items()}, "cat_scales": cat_scales, "categories": ATC_CATEGORIES}, MODELS_DIR / "top2_dl_bigru_trainval.pt")
    meta_te.to_parquet(REPORTS_DIR / "dl_tv_test_preds.parquet", index=False)


if __name__ == "__main__":
    main()
