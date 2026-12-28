"""2.5D Axial-Context (z-1, z, z+1) Lung CT Tumour Segmentation (MSD Task06_Lung):
1. Locks 10 untouched Test patients upfront.
2. Runs strict 5-Fold Patient-Grouped CV on the 53 Dev patients using SMP U-Net (ResNet34 + scSE).
3. Evaluates BOTH the 5-Fold CV Ensemble AND a Full-53 Dev Refit model on the locked 10 Test patients.
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

os.environ.setdefault("OMP_NUM_THREADS", "1")
import nibabel as nib
import numpy as np
import pandas as pd
import segmentation_models_pytorch as smp
import torch
import torch.nn as nn
from PIL import Image
from sklearn.model_selection import KFold
from torch.utils.data import DataLoader, Dataset

from dataset_cxr import save_json, seed_everything, seed_worker
from train_3d_lung_ct import (
    collect_lung_volumes,
    generate_synthetic_lung,
    resolve_or_download_lung_dir,
    split_lung_patients,
    window_lung_ct,
)
from train_cxr_seg import BCEDiceLoss


def precache_25d_lung_slices(
    df: pd.DataFrame, cache_dir: Path, img_size: int = 256, neg_keep_ratio: float = 0.25, seed: int = 42
) -> Tuple[pd.DataFrame, Dict[str, str]]:
    """Pre-cache 2.5D [z-1, z, z+1] Lung HU-windowed slices per patient into cache_dir.
    Returns:
        slice_df: DataFrame of training-eligible 2.5D slices (all tumour slices + sampled negative lung slices).
        vol_paths: Mapping patient_id -> (vol_npy_path, lbl_npy_path) for full 3D patient evaluation.
    """
    cache_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    slice_rows: List[Dict[str, Any]] = []
    vol_paths: Dict[str, Tuple[str, str]] = {}

    for _, row in df.iterrows():
        pid = row["patient_id"]
        v_npy = cache_dir / f"{pid}_vol.npy"
        l_npy = cache_dir / f"{pid}_lbl.npy"
        if not (v_npy.exists() and l_npy.exists()):
            vol = nib.load(row["image_path"]).get_fdata()
            lbl = (nib.load(row["label_path"]).get_fdata() > 0).astype(np.uint8)
            # Resize XY to img_size cleanly
            if vol.shape[0] != img_size or vol.shape[1] != img_size:
                d = vol.shape[2]
                v_rs = np.zeros((img_size, img_size, d), dtype=np.float32)
                l_rs = np.zeros((img_size, img_size, d), dtype=np.uint8)
                vol_w = window_lung_ct(vol)
                for z in range(d):
                    v_rs[:, :, z] = np.asarray(
                        Image.fromarray(vol_w[:, :, z]).resize((img_size, img_size), Image.BILINEAR),
                        dtype=np.float32,
                    )
                    l_rs[:, :, z] = (
                        np.asarray(
                            Image.fromarray(lbl[:, :, z] * 255).resize((img_size, img_size), Image.NEAREST),
                            dtype=np.uint8,
                        )
                        > 127
                    ).astype(np.uint8)
                vol_w, lbl = v_rs, l_rs
            else:
                vol_w = window_lung_ct(vol)
            np.save(v_npy, vol_w)
            np.save(l_npy, lbl)

        lbl_arr = np.load(l_npy)
        vol_paths[pid] = (str(v_npy), str(l_npy))
        d = lbl_arr.shape[2]
        for z in range(d):
            has_fg = int(lbl_arr[:, :, z].sum() > 0)
            if has_fg or rng.random() < neg_keep_ratio:
                slice_rows.append({"patient_id": pid, "z": z, "has_fg": has_fg, "v_npy": str(v_npy), "l_npy": str(l_npy)})

    return pd.DataFrame(slice_rows), vol_paths


class Lung25DSliceDataset(Dataset):
    """Returns (3, H, W) = [z-1, z, z+1] HU-windowed CT slices + (1, H, W) binary tumour mask."""

    def __init__(self, slice_df: pd.DataFrame, is_train: bool = False, seed: int = 42) -> None:
        self.df = slice_df.reset_index(drop=True)
        self.is_train = is_train
        self.rng = np.random.default_rng(seed)
        self._cache: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}

    def __len__(self) -> int:
        return len(self.df)

    def _get_vol(self, v_path: str, l_path: str) -> Tuple[np.ndarray, np.ndarray]:
        if v_path not in self._cache:
            self._cache[v_path] = (np.load(v_path), np.load(l_path))
        return self._cache[v_path]

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        row = self.df.iloc[idx]
        vol, lbl = self._get_vol(row["v_npy"], row["l_npy"])
        z = int(row["z"])
        d = vol.shape[2]
        z0, z1, z2 = max(0, z - 1), z, min(d - 1, z + 1)
        x = np.stack([vol[:, :, z0], vol[:, :, z1], vol[:, :, z2]], axis=0).astype(np.float32)
        y = lbl[:, :, z1][None, ...].astype(np.float32)

        if self.is_train:
            if self.rng.random() < 0.5:
                x = np.ascontiguousarray(x[:, :, ::-1])
                y = np.ascontiguousarray(y[:, :, ::-1])
            if self.rng.random() < 0.5:
                scale = float(self.rng.uniform(0.95, 1.05))
                x = np.clip(x * scale, -1.0, 1.0).astype(np.float32)
        return torch.from_numpy(x), torch.from_numpy(y)


def _build_smp_unet(use_imagenet: bool = True) -> nn.Module:
    w = "imagenet" if use_imagenet else None
    try:
        return smp.Unet(encoder_name="resnet34", encoder_weights=w, decoder_attention_type="scse", in_channels=3, classes=1)
    except Exception:
        return smp.Unet(encoder_name="resnet34", encoder_weights=None, decoder_attention_type="scse", in_channels=3, classes=1)


@torch.no_grad()
def predict_patient_3d_probs(
    models: List[nn.Module], v_npy: str, device: torch.device, batch_size: int = 32
) -> np.ndarray:
    """Predict full 3D probability volume (H, W, D) by averaging across models over all axial slices."""
    vol = np.load(v_npy)
    h, w, d = vol.shape
    slices = np.zeros((d, 3, h, w), dtype=np.float32)
    for z in range(d):
        slices[z, 0] = vol[:, :, max(0, z - 1)]
        slices[z, 1] = vol[:, :, z]
        slices[z, 2] = vol[:, :, min(d - 1, z + 1)]

    prob_vol = np.zeros((h, w, d), dtype=np.float32)
    for m in models:
        m.eval()
    use_amp = device.type == "cuda"

    for s0 in range(0, d, batch_size):
        xb = torch.from_numpy(slices[s0 : s0 + batch_size]).to(device)
        batch_probs = np.zeros((xb.size(0), h, w), dtype=np.float32)
        with torch.amp.autocast("cuda", enabled=use_amp):
            for m in models:
                batch_probs += torch.sigmoid(m(xb))[:, 0].cpu().numpy()
        batch_probs /= len(models)
        for bi in range(xb.size(0)):
            prob_vol[:, :, s0 + bi] = batch_probs[bi]
    return prob_vol


def evaluate_patients_3d(
    models: List[nn.Module],
    patient_ids: List[str],
    vol_paths: Dict[str, Tuple[str, str]],
    device: torch.device,
    thresholds: Tuple[float, ...] = (0.35, 0.45, 0.50, 0.55, 0.65),
    fixed_thr: Optional[float] = None,
) -> Tuple[Dict[str, Any], float]:
    probs_vols, gt_vols = [], []
    for pid in patient_ids:
        v_p, l_p = vol_paths[pid]
        probs_vols.append(predict_patient_3d_probs(models, v_p, device))
        gt_vols.append(np.load(l_p) > 0)

    def _score_at(thr: float) -> Tuple[float, float, float, float]:
        ds, ious, ps, rs = [], [], [], []
        for pv, gv in zip(probs_vols, gt_vols):
            pb = pv >= thr
            inter = float(np.logical_and(pb, gv).sum())
            union = float(np.logical_or(pb, gv).sum())
            denom = float(pb.sum() + gv.sum())
            ds.append((2.0 * inter) / max(denom, 1e-8) if denom > 0 else 1.0)
            ious.append(inter / max(union, 1e-8) if union > 0 else 1.0)
            ps.append(inter / max(float(pb.sum()), 1e-8))
            rs.append(inter / max(float(gv.sum()), 1e-8))
        return float(np.mean(ds)), float(np.mean(ious)), float(np.mean(ps)), float(np.mean(rs))

    if fixed_thr is None:
        best_thr, best_d = 0.5, -1.0
        for t in thresholds:
            d, _, _, _ = _score_at(t)
            if d > best_d:
                best_d = d
                best_thr = t
    else:
        best_thr = fixed_thr

    d, iou, prec, rec = _score_at(best_thr)
    return {
        "n_patients": len(patient_ids),
        "threshold": round(best_thr, 2),
        "dice_mean": round(d, 4),
        "iou_mean": round(iou, 4),
        "precision_mean": round(prec, 4),
        "recall_mean": round(rec, 4),
    }, best_thr


def train_fold(
    slice_df_tr: pd.DataFrame,
    val_pids: Optional[List[str]],
    vol_paths: Dict[str, Tuple[str, str]],
    epochs: int,
    batch_size: int,
    device: torch.device,
    use_imagenet: bool,
    seed: int,
    tag: str,
) -> Tuple[nn.Module, int, float, float]:
    model = _build_smp_unet(use_imagenet=use_imagenet).to(device)
    criterion = BCEDiceLoss(bce_weight=0.5)
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(epochs, 1), eta_min=1e-5)
    use_amp = device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    ds_tr = Lung25DSliceDataset(slice_df_tr, is_train=True, seed=seed)
    gen = torch.Generator().manual_seed(seed)
    loader = DataLoader(ds_tr, batch_size=batch_size, shuffle=True, num_workers=0, worker_init_fn=seed_worker, generator=gen, pin_memory=(device.type == "cuda"))

    best_dice, best_epoch, best_thr = -1.0, epochs, 0.5
    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    eval_every = max(1, epochs // 5)

    for ep in range(1, epochs + 1):
        model.train()
        loss_sum, seen = 0.0, 0
        for xb, yb in loader:
            xb, yb = xb.to(device, non_blocking=True), yb.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=use_amp):
                loss = criterion(model(xb), yb)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            scaler.step(optimizer)
            scaler.update()
            loss_sum += float(loss.item()) * xb.size(0)
            seen += xb.size(0)
        scheduler.step()

        if val_pids is not None and (ep % eval_every == 0 or ep == epochs):
            metrics, thr = evaluate_patients_3d([model], val_pids, vol_paths, device)
            print(f"[{tag}] Epoch {ep:02d}/{epochs:02d} | tr_loss={loss_sum / seen:.4f} | val_3D_Dice={metrics['dice_mean']:.4f}")
            if metrics["dice_mean"] > best_dice:
                best_dice = metrics["dice_mean"]
                best_epoch = ep
                best_thr = thr
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        elif val_pids is None and (ep % eval_every == 0 or ep == epochs):
            print(f"[{tag}] Epoch {ep:02d}/{epochs:02d} | tr_loss={loss_sum / seen:.4f} (Full Dev Refit)")

    if val_pids is not None:
        model.load_state_dict(best_state)
    return model, best_epoch, best_dice, best_thr


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--img-size", type=int, default=256)
    parser.add_argument("--n-folds", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--synthetic-smoke", action="store_true")
    parser.add_argument("--no-imagenet-weights", action="store_true")
    args = parser.parse_args()

    seed_everything(args.seed)
    torch.set_float32_matmul_precision("high")
    root = Path(__file__).resolve().parent.parent
    models_dir = root / "models"
    reports_dir = root / "reports"
    models_dir.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)

    task_dir = (
        generate_synthetic_lung(root / "data" / "synthetic_lung_cv", n_vols=15, shape=(64, 64, 32), seed=args.seed)
        if args.synthetic_smoke
        else resolve_or_download_lung_dir()
    )
    df_all = collect_lung_volumes(task_dir)
    # Lock 15% Test patients (~10 patients) upfront, keep 85% Dev (~53 patients) for 5-Fold CV + Full Refit
    tr_df, va_df, te_df = split_lung_patients(df_all, seed=args.seed)
    dev_df = pd.concat([tr_df, va_df], ignore_index=True)
    assert set(dev_df["patient_id"]).isdisjoint(set(te_df["patient_id"]))

    cache_dir = Path("/tmp/msd_lung_25d_cache") if not args.synthetic_smoke else (root / "data" / "synthetic_lung_25d_cache")
    print(f"[1/4] Pre-caching 2.5D CT slices ({args.img_size}x{args.img_size}) for {len(df_all)} patients...")
    slice_all, vol_paths = precache_25d_lung_slices(df_all, cache_dir=cache_dir, img_size=args.img_size, seed=args.seed)

    dev_pids = dev_df["patient_id"].to_numpy()
    te_pids = te_df["patient_id"].tolist()
    print(f"Locked Test={len(te_pids)} patients | Dev for {args.n_folds}-Fold CV + Refit={len(dev_pids)} patients")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_imagenet = not args.no_imagenet_weights

    # 2. Strict Patient-Grouped 5-Fold CV on Dev patients
    print(f"[2/4] Running {args.n_folds}-Fold Patient-Grouped CV (SMP U-Net ResNet34+scSE)...")
    kf = KFold(n_splits=args.n_folds, shuffle=True, random_state=args.seed)
    fold_models: List[nn.Module] = []
    fold_dices, fold_epochs, fold_thrs = [], [], []

    for f_idx, (tr_i, va_i) in enumerate(kf.split(dev_pids), start=1):
        tr_p = set(dev_pids[tr_i].tolist())
        va_p = dev_pids[va_i].tolist()
        assert tr_p.isdisjoint(set(va_p)) and tr_p.isdisjoint(set(te_pids)) and set(va_p).isdisjoint(set(te_pids))

        s_tr = slice_all.loc[slice_all["patient_id"].isin(tr_p)].copy()
        m_f, best_ep, best_d, best_t = train_fold(
            s_tr, va_p, vol_paths, args.epochs, args.batch_size, device, use_imagenet, args.seed + f_idx, f"Fold{f_idx}"
        )
        fold_models.append(m_f.cpu())
        fold_dices.append(best_d)
        fold_epochs.append(best_ep)
        fold_thrs.append(best_t)
        torch.save({"state_dict": m_f.state_dict()}, models_dir / f"lung_25d_unet_fold{f_idx}.pt")

    cv_mean = round(float(np.mean(fold_dices)), 4)
    cv_std = round(float(np.std(fold_dices)), 4)
    opt_epochs = max(1, int(round(float(np.median(fold_epochs)))))
    opt_thr = round(float(np.mean(fold_thrs)), 2)
    print(f"5-Fold CV Patient-Level 3D Dice: {cv_mean:.4f} ± {cv_std:.4f} | Optimal epochs={opt_epochs} | thr={opt_thr}")

    # 3. Full Dev Refit (all 53 Dev patients, zero validation peeking)
    print(f"[3/4] Refitting best architecture on ALL {len(dev_pids)} Dev patients for {opt_epochs} epochs...")
    s_dev = slice_all.loc[slice_all["patient_id"].isin(set(dev_pids.tolist()))].copy()
    refit_model, _, _, _ = train_fold(
        s_dev, None, vol_paths, opt_epochs, args.batch_size, device, use_imagenet, args.seed + 99, "FullDev_Refit"
    )
    torch.save({"state_dict": refit_model.state_dict()}, models_dir / "lung_25d_unet_fulldev_refit.pt")

    # 4. Final Untouched Test Evaluation (10 Locked Patients)
    print(f"[4/4] Evaluating ONCE on locked {len(te_pids)} Test patients...")
    dev_fold_gpu = [m.to(device) for m in fold_models]
    ens_res, _ = evaluate_patients_3d(dev_fold_gpu, te_pids, vol_paths, device, fixed_thr=opt_thr)
    refit_res, _ = evaluate_patients_3d([refit_model.to(device)], te_pids, vol_paths, device, fixed_thr=opt_thr)

    rows = [
        {"model": f"SMP_25D_UNet_{args.n_folds}Fold_Ensemble", **ens_res},
        {"model": "SMP_25D_UNet_FullDev_Refit", **refit_res},
    ]
    res_df = pd.DataFrame(rows)
    res_df.to_csv(reports_dir / "lung_v2_cv_refit_benchmark.csv", index=False)
    save_json(
        {
            "cv_dice_mean": cv_mean,
            "cv_dice_std": cv_std,
            "fold_dices": fold_dices,
            "optimal_epochs": opt_epochs,
            "optimal_thr": opt_thr,
            "dev_patients": len(dev_pids),
            "locked_test_patients": len(te_pids),
        },
        reports_dir / "lung_v2_cv_summary.json",
    )
    print("\n=== Locked Untouched Test Benchmark (Task06_Lung v2) ===")
    print(res_df.to_string(index=False))


if __name__ == "__main__":
    main()
