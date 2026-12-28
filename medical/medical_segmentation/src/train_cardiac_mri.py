"""Stage 5: 3D Cardiac MRI Left Atrium Segmentation (MSD Task02_Heart).

New Modality: Single-channel 3D Cardiac MRI (Left Atrium) via official public MONAI S3 mirror
(`https://msd-for-monai.s3-us-west-2.amazonaws.com/Task02_Heart.tar`, ~0.4 GB, 0 bytes locally).

Pipeline:
- Locks 20% unseen Test patients upfront (zero leakage).
- Computes Dev-only EDA (voxel imbalance, slice counts, empty masks).
- Applies nonzero per-volume MRI z-score normalization, clips [-3, 3] -> [-1, 1],
  and pre-caches float16 volumes into /tmp/msd_cardiac_cache/.
- Trains 2.5D SMP U-Net (ResNet34 + scSE) with DiceFocalLoss(sigmoid=True), AMP,
  streaming per-patient 3D evaluation, disk-backed fold checkpoints, and num_workers=0.
- Benchmarks 5-Fold CV Ensemble vs. Full-Dev Refit on locked Test patients (Dice, IoU, Precision, Recall, HD95).
"""

from __future__ import annotations

import argparse
import gc
import os
import tarfile
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

os.environ.setdefault("OMP_NUM_THREADS", "1")
import nibabel as nib
import numpy as np
import pandas as pd
import segmentation_models_pytorch as smp
import torch
import torch.nn as nn
from monai.losses import DiceFocalLoss
from PIL import Image
from sklearn.model_selection import KFold, train_test_split
from torch.utils.data import DataLoader, Dataset

from dataset_cxr import save_json, seed_everything, seed_worker
from metrics_seg import compute_hd95

MSD_HEART_URL = "https://msd-for-monai.s3-us-west-2.amazonaws.com/Task02_Heart.tar"


def normalize_cardiac_mri(vol_hwd: np.ndarray) -> np.ndarray:
    """Per-volume nonzero z-score normalization clipped to [-3, 3] and scaled to [-1, 1]."""
    arr = vol_hwd.astype(np.float32)
    nz = arr > 0
    if nz.any():
        mu = float(arr[nz].mean())
        sd = float(arr[nz].std()) + 1e-6
        out = np.zeros_like(arr, dtype=np.float32)
        out[nz] = np.clip((arr[nz] - mu) / sd, -3.0, 3.0) / 3.0
        return out
    return np.zeros_like(arr, dtype=np.float32)


def generate_synthetic_cardiac(
    out_dir: Path, n_vols: int = 10, shape: Tuple[int, int, int] = (64, 64, 24), seed: int = 42
) -> Path:
    """Generate synthetic 3D Cardiac MRI Left Atrium volumes for offline unit/smoke tests."""
    rng = np.random.default_rng(seed)
    img_dir = out_dir / "imagesTr"
    lbl_dir = out_dir / "labelsTr"
    img_dir.mkdir(parents=True, exist_ok=True)
    lbl_dir.mkdir(parents=True, exist_ok=True)

    h, w, d = shape
    yy, xx, zz = np.ogrid[:h, :w, :d]
    affine = np.eye(4, dtype=np.float32)

    for i in range(n_vols):
        pid = f"la_{i:03d}"
        vol = np.clip(rng.normal(loc=40.0, scale=15.0, size=shape), 0.0, 250.0).astype(np.float32)
        cx, cy, cz = int(rng.integers(w // 3, (2 * w) // 3)), int(rng.integers(h // 3, (2 * h) // 3)), d // 2
        la = (((xx - cx) / max(6, w // 5)) ** 2 + ((yy - cy) / max(6, h // 5)) ** 2 + ((zz - cz) / max(3, d // 4)) ** 2) <= 1.0
        vol[la] = rng.normal(loc=140.0, scale=20.0, size=int(la.sum())).astype(np.float32)
        lbl = la.astype(np.uint8)
        nib.save(nib.Nifti1Image(vol, affine), str(img_dir / f"{pid}.nii.gz"))
        nib.save(nib.Nifti1Image(lbl, affine), str(lbl_dir / f"{pid}.nii.gz"))
    return out_dir


def resolve_or_download_cardiac_dir() -> Path:
    """Locate local/Kaggle Task02_Heart or download from public MONAI S3 mirror into /tmp."""
    here = Path(__file__).resolve().parent.parent
    for c in (here / "data" / "Task02_Heart", Path("/tmp/msd_cardiac/Task02_Heart")):
        if (c / "imagesTr").exists() and (c / "labelsTr").exists():
            return c
    kaggle_input = Path("/kaggle/input")
    if kaggle_input.exists():
        for p in kaggle_input.rglob("Task02_Heart"):
            if (p / "imagesTr").exists() and (p / "labelsTr").exists():
                return p

    dl_root = Path("/tmp/msd_cardiac")
    dl_root.mkdir(parents=True, exist_ok=True)
    tar_p = dl_root / "Task02_Heart.tar"
    if not tar_p.exists():
        print(f"Downloading Task02_Heart.tar from {MSD_HEART_URL} ...")
        urllib.request.urlretrieve(MSD_HEART_URL, str(tar_p))
    print(f"Extracting {tar_p} ...")
    with tarfile.open(tar_p, "r") as tf:
        tf.extractall(dl_root)
    tar_p.unlink(missing_ok=True)
    return dl_root / "Task02_Heart"


def collect_cardiac_volumes(task_dir: Path) -> pd.DataFrame:
    imgs = sorted([p for p in (task_dir / "imagesTr").glob("*.nii*") if not p.name.startswith("._")])
    lbls = {p.name: p for p in (task_dir / "labelsTr").glob("*.nii*") if not p.name.startswith("._")}
    rows = []
    for ip in imgs:
        if ip.name in lbls:
            pid = ip.name.replace(".nii.gz", "").replace(".nii", "")
            rows.append({"patient_id": pid, "image_path": str(ip), "label_path": str(lbls[ip.name])})
    return pd.DataFrame(rows)


def split_cardiac_patients(df: pd.DataFrame, test_size: float = 0.20, seed: int = 42) -> Tuple[pd.DataFrame, pd.DataFrame]:
    dev_df, te_df = train_test_split(df, test_size=test_size, random_state=seed)
    assert set(dev_df["patient_id"]).isdisjoint(set(te_df["patient_id"]))
    return dev_df.reset_index(drop=True), te_df.reset_index(drop=True)


def compute_cardiac_dev_eda(dev_df: pd.DataFrame, n_locked_test: int) -> Dict[str, Any]:
    total_voxels, fg_voxels, total_slices, fg_slices, empty_vols = 0, 0, 0, 0, 0
    for _, row in dev_df.iterrows():
        lbl = nib.load(row["label_path"]).get_fdata() > 0
        total_voxels += int(lbl.size)
        v_fg = int(lbl.sum())
        fg_voxels += v_fg
        total_slices += int(lbl.shape[2])
        fg_slices += int((lbl.sum(axis=(0, 1)) > 0).sum())
        if v_fg == 0:
            empty_vols += 1
    return {
        "n_dev_patients": int(len(dev_df)),
        "n_locked_test_patients": int(n_locked_test),
        "total_dev_slices": int(total_slices),
        "fg_dev_slices": int(fg_slices),
        "fg_slice_ratio": round(fg_slices / max(total_slices, 1), 4),
        "fg_voxel_ratio": round(fg_voxels / max(total_voxels, 1), 6),
        "empty_mask_volumes": int(empty_vols),
    }


def precache_cardiac_25d_slices(
    df: pd.DataFrame, cache_dir: Path, img_size: int = 256, neg_keep_ratio: float = 0.30, seed: int = 42
) -> Tuple[pd.DataFrame, Dict[str, Tuple[str, str]]]:
    """Pre-cache float16 normalized 3D Cardiac MRI volumes into cache_dir."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    slice_rows: List[Dict[str, Any]] = []
    vol_paths: Dict[str, Tuple[str, str]] = {}

    for _, row in df.iterrows():
        pid = row["patient_id"]
        v_npy = cache_dir / f"{pid}_vol.npy"
        l_npy = cache_dir / f"{pid}_lbl.npy"
        if not (v_npy.exists() and l_npy.exists()):
            vol_n = normalize_cardiac_mri(nib.load(row["image_path"]).get_fdata())
            lbl = (nib.load(row["label_path"]).get_fdata() > 0).astype(np.uint8)
            if vol_n.shape[0] != img_size or vol_n.shape[1] != img_size:
                d = vol_n.shape[2]
                v_rs = np.zeros((img_size, img_size, d), dtype=np.float32)
                l_rs = np.zeros((img_size, img_size, d), dtype=np.uint8)
                for z in range(d):
                    v_rs[:, :, z] = np.asarray(
                        Image.fromarray(vol_n[:, :, z]).resize((img_size, img_size), Image.BILINEAR), dtype=np.float32
                    )
                    l_rs[:, :, z] = (
                        np.asarray(Image.fromarray(lbl[:, :, z] * 255).resize((img_size, img_size), Image.NEAREST), dtype=np.uint8)
                        > 127
                    ).astype(np.uint8)
                vol_n, lbl = v_rs, l_rs
            np.save(v_npy, vol_n.astype(np.float16))
            np.save(l_npy, lbl)

        lbl_arr = np.load(l_npy)
        vol_paths[pid] = (str(v_npy), str(l_npy))
        d = lbl_arr.shape[2]
        for z in range(d):
            has_fg = int(lbl_arr[:, :, z].sum() > 0)
            if has_fg or rng.random() < neg_keep_ratio:
                slice_rows.append({"patient_id": pid, "z": z, "has_fg": has_fg, "v_npy": str(v_npy), "l_npy": str(l_npy)})

    return pd.DataFrame(slice_rows), vol_paths


class Cardiac25DSliceDataset(Dataset):
    """Returns (3, H, W) = [z-1, z, z+1] normalized Cardiac MRI slices + (1, H, W) binary mask."""

    def __init__(self, slice_df: pd.DataFrame, is_train: bool = False, seed: int = 42) -> None:
        self.df = slice_df.reset_index(drop=True)
        self.is_train = is_train
        self.rng = np.random.default_rng(seed)
        self._cache: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}

    def __len__(self) -> int:
        return len(self.df)

    def _get_vol(self, v_path: str, l_path: str) -> Tuple[np.ndarray, np.ndarray]:
        if v_path not in self._cache:
            self._cache[v_path] = (np.load(v_path, mmap_mode="r"), np.load(l_path, mmap_mode="r"))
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


def _build_cardiac_unet(use_imagenet: bool = True, device: Optional[torch.device] = None) -> nn.Module:
    w = "imagenet" if use_imagenet else None
    try:
        net = smp.Unet(encoder_name="resnet34", encoder_weights=w, decoder_attention_type="scse", in_channels=3, classes=1)
    except Exception:
        net = smp.Unet(encoder_name="resnet34", encoder_weights=None, decoder_attention_type="scse", in_channels=3, classes=1)
    if device is not None:
        net = net.to(device)
        if device.type == "cuda" and torch.cuda.device_count() > 1:
            net = nn.DataParallel(net)
    return net


def _unwrap_sd(model: nn.Module) -> Dict[str, Any]:
    raw = model.module if isinstance(model, nn.DataParallel) else model
    return {k: v.detach().cpu().clone() for k, v in raw.state_dict().items()}


@torch.no_grad()
def predict_cardiac_3d_probs(models: List[nn.Module], v_npy: str, device: torch.device, batch_size: int = 32) -> np.ndarray:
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
        bp = np.zeros((xb.size(0), h, w), dtype=np.float32)
        with torch.amp.autocast("cuda", enabled=use_amp):
            for m in models:
                bp += torch.sigmoid(m(xb))[:, 0].cpu().numpy()
        bp /= len(models)
        for bi in range(xb.size(0)):
            prob_vol[:, :, s0 + bi] = bp[bi]
    return prob_vol


def evaluate_cardiac_3d(
    models: List[nn.Module],
    patient_ids: List[str],
    vol_paths: Dict[str, Tuple[str, str]],
    device: torch.device,
    thresholds: Tuple[float, ...] = (0.35, 0.45, 0.50, 0.55, 0.65),
    fixed_thr: Optional[float] = None,
    include_hd95: bool = False,
) -> Tuple[Dict[str, Any], float]:
    thr_list = (fixed_thr,) if fixed_thr is not None else thresholds
    metrics_by_thr: Dict[float, List[Dict[str, float]]] = {t: [] for t in thr_list}
    for pid in patient_ids:
        v_p, l_p = vol_paths[pid]
        pv = predict_cardiac_3d_probs(models, v_p, device)
        gv = np.load(l_p) > 0
        for t in thr_list:
            pb = pv >= t
            inter = float(np.logical_and(pb, gv).sum())
            union = float(np.logical_or(pb, gv).sum())
            denom = float(pb.sum() + gv.sum())
            rec = {
                "dice": (2.0 * inter) / max(denom, 1e-8) if denom > 0 else 1.0,
                "iou": inter / max(union, 1e-8) if union > 0 else 1.0,
                "precision": inter / max(float(pb.sum()), 1e-8) if pb.sum() > 0 else (1.0 if gv.sum() == 0 else 0.0),
                "recall": inter / max(float(gv.sum()), 1e-8) if gv.sum() > 0 else 1.0,
            }
            if include_hd95:
                rec["hd95"] = compute_hd95(pb, gv)
            metrics_by_thr[t].append(rec)
        del pv, gv

    best_thr = fixed_thr if fixed_thr is not None else max(thr_list, key=lambda t: float(np.mean([m["dice"] for m in metrics_by_thr[t]])))
    ms = metrics_by_thr[best_thr]
    out: Dict[str, Any] = {
        "n_patients": len(patient_ids),
        "threshold": round(best_thr, 2),
        "dice_mean": round(float(np.mean([m["dice"] for m in ms])), 4),
        "iou_mean": round(float(np.mean([m["iou"] for m in ms])), 4),
        "precision_mean": round(float(np.mean([m["precision"] for m in ms])), 4),
        "recall_mean": round(float(np.mean([m["recall"] for m in ms])), 4),
    }
    if include_hd95:
        out["hd95_px_mean"] = round(float(np.mean([m["hd95"] for m in ms])), 2)
    return out, best_thr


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
    model = _build_cardiac_unet(use_imagenet=use_imagenet, device=device)
    criterion = DiceFocalLoss(sigmoid=True)
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(epochs, 1), eta_min=1e-5)
    use_amp = device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    ds_tr = Cardiac25DSliceDataset(slice_df_tr, is_train=True, seed=seed)
    gen = torch.Generator().manual_seed(seed)
    loader = DataLoader(ds_tr, batch_size=batch_size, shuffle=True, num_workers=0, worker_init_fn=seed_worker, generator=gen, pin_memory=(device.type == "cuda"))

    best_d, best_ep, best_thr = -1.0, epochs, 0.5
    best_state = _unwrap_sd(model)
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
            metrics, thr = evaluate_cardiac_3d([model], val_pids, vol_paths, device, include_hd95=False)
            print(f"[{tag}] Epoch {ep:02d}/{epochs:02d} | tr_loss={loss_sum / max(seen, 1):.4f} | val_3D_Dice={metrics['dice_mean']:.4f}")
            if metrics["dice_mean"] > best_d:
                best_d, best_ep, best_thr = metrics["dice_mean"], ep, thr
                best_state = _unwrap_sd(model)
        elif val_pids is None and (ep % eval_every == 0 or ep == epochs):
            print(f"[{tag}] Epoch {ep:02d}/{epochs:02d} | tr_loss={loss_sum / max(seen, 1):.4f} (Full Dev Refit)")

    clean = _build_cardiac_unet(use_imagenet=False, device=None)
    clean.load_state_dict(best_state if val_pids is not None else _unwrap_sd(model))
    ds_tr._cache.clear()
    del loader, ds_tr, optimizer, scheduler, scaler, model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return clean, best_ep, best_d, best_thr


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
    models_dir, reports_dir = root / "models", root / "reports"
    models_dir.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)

    task_dir = (
        generate_synthetic_cardiac(root / "data" / "synthetic_cardiac", n_vols=10, shape=(64, 64, 24), seed=args.seed)
        if args.synthetic_smoke
        else resolve_or_download_cardiac_dir()
    )
    df_all = collect_cardiac_volumes(task_dir)
    dev_df, te_df = split_cardiac_patients(df_all, test_size=0.20, seed=args.seed)
    eda = compute_cardiac_dev_eda(dev_df, n_locked_test=len(te_df))
    save_json(eda, reports_dir / "cardiac_eda_summary.json")
    print("[1/4] Dev-Only EDA:", eda)

    cache_dir = root / "data" / "synthetic_cardiac_cache" if args.synthetic_smoke else Path("/tmp/msd_cardiac_cache")
    print(f"[2/4] Pre-caching normalized 2.5D Cardiac MRI slices ({args.img_size}x{args.img_size})...")
    slice_all, vol_paths = precache_cardiac_25d_slices(df_all, cache_dir=cache_dir, img_size=args.img_size, seed=args.seed)

    dev_pids = dev_df["patient_id"].to_numpy()
    te_pids = te_df["patient_id"].tolist()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_imagenet = not args.no_imagenet_weights

    print(f"[3/4] Running {args.n_folds}-Fold Patient-Grouped CV (Cardiac MRI Left Atrium, GPUs={torch.cuda.device_count()})...")
    kf = KFold(n_splits=args.n_folds, shuffle=True, random_state=args.seed)
    ckpt_paths: List[Path] = []
    fold_dices, fold_epochs, fold_thrs = [], [], []
    for f_idx, (tr_i, va_i) in enumerate(kf.split(dev_pids), start=1):
        tr_p = set(dev_pids[tr_i].tolist())
        va_p = dev_pids[va_i].tolist()
        assert tr_p.isdisjoint(set(va_p)) and tr_p.isdisjoint(set(te_pids))
        s_tr = slice_all.loc[slice_all["patient_id"].isin(tr_p)].copy()
        m_f, best_ep, best_d, best_t = train_fold(
            s_tr, va_p, vol_paths, args.epochs, args.batch_size, device, use_imagenet, args.seed + f_idx, f"Fold{f_idx}"
        )
        cp = models_dir / f"cardiac_25d_unet_fold{f_idx}.pt"
        torch.save({"state_dict": m_f.state_dict()}, cp)
        ckpt_paths.append(cp)
        fold_dices.append(best_d)
        fold_epochs.append(best_ep)
        fold_thrs.append(best_t)
        del m_f, s_tr
        gc.collect()

    cv_mean = round(float(np.mean(fold_dices)), 4)
    cv_std = round(float(np.std(fold_dices)), 4)
    opt_epochs = max(1, int(round(float(np.median(fold_epochs)))))
    opt_thr = round(float(np.mean(fold_thrs)), 2)

    print(f"[4/4] Refitting on ALL {len(dev_pids)} Dev patients for {opt_epochs} epochs & evaluating ONCE on {len(te_pids)} locked Test patients...")
    s_dev = slice_all.loc[slice_all["patient_id"].isin(set(dev_pids.tolist()))].copy()
    refit_m, _, _, _ = train_fold(s_dev, None, vol_paths, opt_epochs, args.batch_size, device, use_imagenet, args.seed + 99, "FullDev_Refit")
    torch.save({"state_dict": refit_m.state_dict()}, models_dir / "cardiac_25d_unet_fulldev_refit.pt")
    refit_res, _ = evaluate_cardiac_3d([refit_m.to(device)], te_pids, vol_paths, device, fixed_thr=opt_thr, include_hd95=True)
    del refit_m, s_dev
    gc.collect()

    ens_gpu = []
    for cp in ckpt_paths:
        mm = _build_cardiac_unet(use_imagenet=False, device=None)
        mm.load_state_dict(torch.load(cp, map_location="cpu")["state_dict"])
        ens_gpu.append(mm.to(device))
    ens_res, _ = evaluate_cardiac_3d(ens_gpu, te_pids, vol_paths, device, fixed_thr=opt_thr, include_hd95=True)

    res_df = pd.DataFrame([
        {"model": f"SMP_25D_Cardiac_{args.n_folds}Fold_Ensemble", **ens_res},
        {"model": "SMP_25D_Cardiac_FullDev_Refit", **refit_res},
    ])
    res_df.to_csv(reports_dir / "cardiac_benchmark.csv", index=False)
    save_json(
        {
            "cv_dice_mean": cv_mean,
            "cv_dice_std": cv_std,
            "fold_dices": fold_dices,
            "optimal_epochs": opt_epochs,
            "optimal_thr": opt_thr,
            "dev_patients": int(len(dev_pids)),
            "locked_test_patients": int(len(te_pids)),
        },
        reports_dir / "cardiac_cv_summary.json",
    )
    print("\n=== Locked Untouched Test Benchmark (Stage 5 Cardiac MRI — Task02_Heart) ===")
    print(res_df.to_string(index=False))


if __name__ == "__main__":
    main()
