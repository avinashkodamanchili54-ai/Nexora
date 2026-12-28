"""Stage 5 v2: 4-Class Multi-Chamber Cardiac MRI Segmentation (ACDC MICCAI'17).

Classes: 0=Background, 1=Right Ventricle (RV), 2=Myocardium (MYO), 3=Left Ventricle (LV).
Dataset: `samdazel/automated-cardiac-diagnosis-challenge-miccai17` mounted directly in /kaggle/input/
(150 labeled patients = 300 ED/ES 3D cine-MRI frames, 0 bytes downloaded locally, no M&Ms needed yet).

Guarantees:
- Strict patient-level grouping (ED & ES frames of the same patient never split across Dev/Test or folds).
- Uses official `testing` patients (patient101..150) as Locked Test when present.
- float16 /tmp pre-caching, num_workers=0, disk-backed fold checkpoints, streaming 3D evaluation (OOM-safe).
"""

from __future__ import annotations

import argparse
import gc
import os
import re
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


def normalize_acdc_mri(vol_hwd: np.ndarray) -> np.ndarray:
    """Per-volume nonzero z-score normalization clipped to [-3, 3] and scaled to [-1, 1]."""
    arr = vol_hwd.astype(np.float32)
    nz = arr > 0
    if not nz.any():
        return np.zeros_like(arr, dtype=np.float32)
    mu = float(arr[nz].mean())
    sd = float(arr[nz].std()) + 1e-6
    out = np.zeros_like(arr, dtype=np.float32)
    out[nz] = np.clip((arr[nz] - mu) / sd, -3.0, 3.0) / 3.0
    return out


def generate_synthetic_acdc(
    out_dir: Path, n_patients: int = 12, shape: Tuple[int, int, int] = (64, 64, 10), seed: int = 42
) -> Path:
    """Generate synthetic 4-class ACDC cine-MRI frames (0=Bg, 1=RV, 2=MYO, 3=LV) for offline testing."""
    rng = np.random.default_rng(seed)
    h, w, d = shape
    yy, xx = np.ogrid[:h, :w]
    affine = np.eye(4, dtype=np.float32)

    for i in range(1, n_patients + 1):
        split = "training" if i <= int(n_patients * 0.75) else "testing"
        pid = f"patient{i:03d}"
        pdir = out_dir / "database" / split / pid
        pdir.mkdir(parents=True, exist_ok=True)
        cx, cy = w // 2, h // 2
        for frame in ("frame01", "frame12"):
            vol = np.clip(rng.normal(35.0, 12.0, size=shape), 0.0, 250.0).astype(np.float32)
            lbl = np.zeros(shape, dtype=np.uint8)
            r_lv = 8 if frame == "frame01" else 6
            r_myo = r_lv + 4
            dist2 = (xx - cx) ** 2 + (yy - cy) ** 2
            lv_2d = dist2 <= r_lv**2
            myo_2d = np.logical_and(dist2 > r_lv**2, dist2 <= r_myo**2)
            rv_2d = np.logical_and(((xx - (cx + 12)) / 6.0) ** 2 + ((yy - cy) / 8.0) ** 2 <= 1.0, ~myo_2d)
            for z in range(1, d - 1):
                lbl[:, :, z][rv_2d] = 1
                lbl[:, :, z][myo_2d] = 2
                lbl[:, :, z][lv_2d] = 3
                vol[:, :, z][lv_2d] = rng.normal(150.0, 15.0, size=int(lv_2d.sum())).astype(np.float32)
                vol[:, :, z][myo_2d] = rng.normal(85.0, 12.0, size=int(myo_2d.sum())).astype(np.float32)
                vol[:, :, z][rv_2d] = rng.normal(135.0, 15.0, size=int(rv_2d.sum())).astype(np.float32)
            nib.save(nib.Nifti1Image(vol, affine), str(pdir / f"{pid}_{frame}.nii"))
            nib.save(nib.Nifti1Image(lbl, affine), str(pdir / f"{pid}_{frame}_gt.nii"))
    return out_dir


def resolve_acdc_dir() -> Path:
    here = Path(__file__).resolve().parent.parent
    kaggle_input = Path("/kaggle/input")
    if kaggle_input.exists():
        cand = kaggle_input / "automated-cardiac-diagnosis-challenge-miccai17"
        if cand.exists() and any(cand.rglob("*_gt.nii*")):
            return cand
        for p in kaggle_input.iterdir():
            if p.is_dir() and any(p.rglob("patient*_frame*_gt.nii*")):
                return p
    for c in (here / "data" / "acdc", Path("/tmp/acdc")):
        if c.exists() and any(c.rglob("*_gt.nii*")):
            return c
    raise FileNotFoundError("ACDC dataset not found in /kaggle/input/ or local data/acdc.")


def collect_acdc_frames(root_dir: Path) -> pd.DataFrame:
    """Pair every patientXXX_frameYY.nii* with patientXXX_frameYY_gt.nii* (skipping *_4d.nii*)."""
    pat = re.compile(r"^(patient\d+)_(frame\d+)\.nii(\.gz)?$")
    rows: List[Dict[str, str]] = []
    for p in sorted(root_dir.rglob("*.nii*")):
        if p.name.startswith("._") or "_4d." in p.name or "_gt." in p.name:
            continue
        m = pat.match(p.name)
        if not m:
            continue
        pid, frame, ext = m.group(1), m.group(2), m.group(3) or ""
        gt_path = p.parent / f"{pid}_{frame}_gt.nii{ext}"
        if not gt_path.exists():
            continue
        split = "testing" if "testing" in p.parts else "training"
        rows.append(
            {
                "frame_id": f"{pid}_{frame}",
                "patient_id": pid,
                "split": split,
                "image_path": str(p),
                "label_path": str(gt_path),
            }
        )
    return pd.DataFrame(rows)


def split_acdc_patients(df: pd.DataFrame, seed: int = 42) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Use official testing patients as Locked Test if present; else 20% patient-grouped split."""
    if (df["split"] == "testing").any() and (df["split"] == "training").any():
        dev_df = df.loc[df["split"] == "training"].reset_index(drop=True)
        te_df = df.loc[df["split"] == "testing"].reset_index(drop=True)
    else:
        pids = sorted(df["patient_id"].unique().tolist())
        dev_p, te_p = train_test_split(pids, test_size=0.20, random_state=seed)
        dev_df = df.loc[df["patient_id"].isin(set(dev_p))].reset_index(drop=True)
        te_df = df.loc[df["patient_id"].isin(set(te_p))].reset_index(drop=True)
    assert set(dev_df["patient_id"]).isdisjoint(set(te_df["patient_id"]))
    return dev_df, te_df


def compute_acdc_dev_eda(dev_df: pd.DataFrame, n_test_patients: int) -> Dict[str, Any]:
    tot_vox, rv_vox, myo_vox, lv_vox, tot_sl, fg_sl = 0, 0, 0, 0, 0, 0
    for _, row in dev_df.iterrows():
        lbl = np.rint(nib.load(row["label_path"]).get_fdata()).astype(np.uint8)
        tot_vox += int(lbl.size)
        rv_vox += int((lbl == 1).sum())
        myo_vox += int((lbl == 2).sum())
        lv_vox += int((lbl == 3).sum())
        tot_sl += int(lbl.shape[2])
        fg_sl += int(((lbl > 0).sum(axis=(0, 1)) > 0).sum())
    return {
        "n_dev_patients": int(dev_df["patient_id"].nunique()),
        "n_dev_frames": int(len(dev_df)),
        "n_locked_test_patients": int(n_test_patients),
        "total_dev_slices": int(tot_sl),
        "fg_dev_slices": int(fg_sl),
        "rv_voxel_ratio": round(rv_vox / max(tot_vox, 1), 6),
        "myo_voxel_ratio": round(myo_vox / max(tot_vox, 1), 6),
        "lv_voxel_ratio": round(lv_vox / max(tot_vox, 1), 6),
    }


def precache_acdc_25d_slices(
    df: pd.DataFrame, cache_dir: Path, img_size: int = 256
) -> Tuple[pd.DataFrame, Dict[str, Tuple[str, str]]]:
    """Pre-cache float16 normalized 4-class ACDC frames once into cache_dir."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    slice_rows: List[Dict[str, Any]] = []
    frame_paths: Dict[str, Tuple[str, str]] = {}

    for _, row in df.iterrows():
        fid = row["frame_id"]
        pid = row["patient_id"]
        v_npy = cache_dir / f"{fid}_vol.npy"
        l_npy = cache_dir / f"{fid}_lbl.npy"
        if not (v_npy.exists() and l_npy.exists()):
            vol_n = normalize_acdc_mri(nib.load(row["image_path"]).get_fdata())
            lbl = np.clip(np.rint(nib.load(row["label_path"]).get_fdata()), 0, 3).astype(np.uint8)
            if vol_n.shape[0] != img_size or vol_n.shape[1] != img_size:
                d = vol_n.shape[2]
                v_rs = np.zeros((img_size, img_size, d), dtype=np.float32)
                l_rs = np.zeros((img_size, img_size, d), dtype=np.uint8)
                for z in range(d):
                    v_rs[:, :, z] = np.asarray(
                        Image.fromarray(vol_n[:, :, z]).resize((img_size, img_size), Image.BILINEAR), dtype=np.float32
                    )
                    l_rs[:, :, z] = np.asarray(
                        Image.fromarray(lbl[:, :, z], mode="L").resize((img_size, img_size), Image.NEAREST), dtype=np.uint8
                    )
                vol_n, lbl = v_rs, l_rs
            np.save(v_npy, vol_n.astype(np.float16))
            np.save(l_npy, lbl)

        lbl_arr = np.load(l_npy)
        frame_paths[fid] = (str(v_npy), str(l_npy))
        for z in range(lbl_arr.shape[2]):
            slice_rows.append({"frame_id": fid, "patient_id": pid, "z": z, "v_npy": str(v_npy), "l_npy": str(l_npy)})

    return pd.DataFrame(slice_rows), frame_paths


class ACDC25DSliceDataset(Dataset):
    """Returns (3, H, W) = [z-1, z, z+1] normalized cine-MRI + (1, H, W) long mask (0/1/2/3)."""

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
        y = lbl[:, :, z1][None, ...].astype(np.int64)
        if self.is_train:
            if self.rng.random() < 0.5:
                x = np.ascontiguousarray(x[:, :, ::-1])
                y = np.ascontiguousarray(y[:, :, ::-1])
            if self.rng.random() < 0.5:
                x = np.clip(x * float(self.rng.uniform(0.95, 1.05)), -1.0, 1.0).astype(np.float32)
        return torch.from_numpy(x), torch.from_numpy(y)


def _build_acdc_unet(use_imagenet: bool = True, device: Optional[torch.device] = None) -> nn.Module:
    w = "imagenet" if use_imagenet else None
    try:
        net = smp.Unet(encoder_name="resnet34", encoder_weights=w, decoder_attention_type="scse", in_channels=3, classes=4)
    except Exception:
        net = smp.Unet(encoder_name="resnet34", encoder_weights=None, decoder_attention_type="scse", in_channels=3, classes=4)
    if device is not None:
        net = net.to(device)
        if device.type == "cuda" and torch.cuda.device_count() > 1:
            net = nn.DataParallel(net)
    return net


def _unwrap_sd(model: nn.Module) -> Dict[str, Any]:
    raw = model.module if isinstance(model, nn.DataParallel) else model
    return {k: v.detach().cpu().clone() for k, v in raw.state_dict().items()}


@torch.no_grad()
def predict_acdc_frame_probs(models: List[nn.Module], v_npy: str, device: torch.device, batch_size: int = 32) -> np.ndarray:
    vol = np.load(v_npy)
    h, w, d = vol.shape
    slices = np.zeros((d, 3, h, w), dtype=np.float32)
    for z in range(d):
        slices[z, 0] = vol[:, :, max(0, z - 1)]
        slices[z, 1] = vol[:, :, z]
        slices[z, 2] = vol[:, :, min(d - 1, z + 1)]
    prob_vol = np.zeros((4, h, w, d), dtype=np.float32)
    for m in models:
        m.eval()
    use_amp = device.type == "cuda"
    for s0 in range(0, d, batch_size):
        xb = torch.from_numpy(slices[s0 : s0 + batch_size]).to(device)
        bp = np.zeros((xb.size(0), 4, h, w), dtype=np.float32)
        with torch.amp.autocast("cuda", enabled=use_amp):
            for m in models:
                bp += torch.softmax(m(xb), dim=1).cpu().numpy()
        bp /= len(models)
        for bi in range(xb.size(0)):
            prob_vol[:, :, :, s0 + bi] = bp[bi]
    return prob_vol


def evaluate_acdc_3d(
    models: List[nn.Module], frame_ids: List[str], frame_paths: Dict[str, Tuple[str, str]], device: torch.device, include_hd95: bool = False
) -> Dict[str, Any]:
    """Streaming per-frame 4-class evaluation (RV=1, MYO=2, LV=3)."""
    cls_dice = {1: [], 2: [], 3: []}
    cls_hd95 = {1: [], 2: [], 3: []}
    for fid in frame_ids:
        v_p, l_p = frame_paths[fid]
        pv = predict_acdc_frame_probs(models, v_p, device)
        pred = np.argmax(pv, axis=0)
        gt = np.load(l_p)
        for c in (1, 2, 3):
            pb, gv = (pred == c), (gt == c)
            inter = float(np.logical_and(pb, gv).sum())
            denom = float(pb.sum() + gv.sum())
            cls_dice[c].append((2.0 * inter) / max(denom, 1e-8) if denom > 0 else 1.0)
            if include_hd95:
                cls_hd95[c].append(compute_hd95(pb, gv))
        del pv, pred, gt

    d_rv = float(np.mean(cls_dice[1]))
    d_myo = float(np.mean(cls_dice[2]))
    d_lv = float(np.mean(cls_dice[3]))
    out: Dict[str, Any] = {
        "n_frames": len(frame_ids),
        "dice_rv": round(d_rv, 4),
        "dice_myo": round(d_myo, 4),
        "dice_lv": round(d_lv, 4),
        "mean_dice": round((d_rv + d_myo + d_lv) / 3.0, 4),
    }
    if include_hd95:
        out["hd95_rv_px"] = round(float(np.mean(cls_hd95[1])), 2)
        out["hd95_myo_px"] = round(float(np.mean(cls_hd95[2])), 2)
        out["hd95_lv_px"] = round(float(np.mean(cls_hd95[3])), 2)
    return out


def train_fold(
    slice_df_tr: pd.DataFrame,
    val_fids: Optional[List[str]],
    frame_paths: Dict[str, Tuple[str, str]],
    epochs: int,
    batch_size: int,
    device: torch.device,
    use_imagenet: bool,
    seed: int,
    tag: str,
) -> Tuple[nn.Module, int, float]:
    model = _build_acdc_unet(use_imagenet=use_imagenet, device=device)
    criterion = DiceFocalLoss(softmax=True, to_onehot_y=True)
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(epochs, 1), eta_min=1e-5)
    use_amp = device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    ds_tr = ACDC25DSliceDataset(slice_df_tr, is_train=True, seed=seed)
    gen = torch.Generator().manual_seed(seed)
    loader = DataLoader(ds_tr, batch_size=batch_size, shuffle=True, num_workers=0, worker_init_fn=seed_worker, generator=gen, pin_memory=(device.type == "cuda"))

    best_d, best_ep = -1.0, epochs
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

        if val_fids is not None and (ep % eval_every == 0 or ep == epochs):
            m = evaluate_acdc_3d([model], val_fids, frame_paths, device, include_hd95=False)
            print(f"[{tag}] Epoch {ep:02d}/{epochs:02d} | tr_loss={loss_sum / max(seen, 1):.4f} | val_mean={m['mean_dice']:.4f} (RV={m['dice_rv']:.4f}, MYO={m['dice_myo']:.4f}, LV={m['dice_lv']:.4f})")
            if m["mean_dice"] > best_d:
                best_d, best_ep = m["mean_dice"], ep
                best_state = _unwrap_sd(model)
        elif val_fids is None and (ep % eval_every == 0 or ep == epochs):
            print(f"[{tag}] Epoch {ep:02d}/{epochs:02d} | tr_loss={loss_sum / max(seen, 1):.4f} (Full Dev Refit)")

    clean = _build_acdc_unet(use_imagenet=False, device=None)
    clean.load_state_dict(best_state if val_fids is not None else _unwrap_sd(model))
    ds_tr._cache.clear()
    del loader, ds_tr, optimizer, scheduler, scaler, model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return clean, best_ep, best_d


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
        generate_synthetic_acdc(root / "data" / "synthetic_acdc", n_patients=12, shape=(64, 64, 10), seed=args.seed)
        if args.synthetic_smoke
        else resolve_acdc_dir()
    )
    df_all = collect_acdc_frames(task_dir)
    dev_df, te_df = split_acdc_patients(df_all, seed=args.seed)
    eda = compute_acdc_dev_eda(dev_df, n_test_patients=int(te_df["patient_id"].nunique()))
    save_json(eda, reports_dir / "acdc_eda_summary.json")
    print("[1/4] Dev-Only EDA:", eda)

    cache_dir = root / "data" / "synthetic_acdc_cache" if args.synthetic_smoke else Path("/tmp/acdc_cache")
    print(f"[2/4] Pre-caching normalized 4-class ACDC slices ({args.img_size}x{args.img_size})...")
    slice_all, frame_paths = precache_acdc_25d_slices(df_all, cache_dir=cache_dir, img_size=args.img_size)

    dev_pids = np.array(sorted(dev_df["patient_id"].unique().tolist()))
    te_fids = te_df["frame_id"].tolist()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_imagenet = not args.no_imagenet_weights

    print(f"[3/4] Running {args.n_folds}-Fold Patient-Grouped CV (4-Class ACDC, GPUs={torch.cuda.device_count()})...")
    kf = KFold(n_splits=args.n_folds, shuffle=True, random_state=args.seed)
    ckpt_paths: List[Path] = []
    fold_dices, fold_epochs = [], []
    for f_idx, (tr_i, va_i) in enumerate(kf.split(dev_pids), start=1):
        tr_p = set(dev_pids[tr_i].tolist())
        va_p = set(dev_pids[va_i].tolist())
        assert tr_p.isdisjoint(va_p) and tr_p.isdisjoint(set(te_df["patient_id"]))
        s_tr = slice_all.loc[slice_all["patient_id"].isin(tr_p)].copy()
        va_fids = dev_df.loc[dev_df["patient_id"].isin(va_p), "frame_id"].tolist()
        m_f, best_ep, best_d = train_fold(
            s_tr, va_fids, frame_paths, args.epochs, args.batch_size, device, use_imagenet, args.seed + f_idx, f"Fold{f_idx}"
        )
        cp = models_dir / f"acdc_25d_unet_fold{f_idx}.pt"
        torch.save({"state_dict": m_f.state_dict()}, cp)
        ckpt_paths.append(cp)
        fold_dices.append(best_d)
        fold_epochs.append(best_ep)
        del m_f, s_tr
        gc.collect()

    cv_mean = round(float(np.mean(fold_dices)), 4)
    cv_std = round(float(np.std(fold_dices)), 4)
    opt_epochs = max(1, int(round(float(np.median(fold_epochs)))))

    print(f"[4/4] Refitting on ALL {len(dev_pids)} Dev patients for {opt_epochs} epochs & evaluating ONCE on {len(te_fids)} locked Test frames...")
    s_dev = slice_all.loc[slice_all["patient_id"].isin(set(dev_pids.tolist()))].copy()
    refit_m, _, _ = train_fold(s_dev, None, frame_paths, opt_epochs, args.batch_size, device, use_imagenet, args.seed + 99, "FullDev_Refit")
    torch.save({"state_dict": refit_m.state_dict()}, models_dir / "acdc_25d_unet_fulldev_refit.pt")
    refit_res = evaluate_acdc_3d([refit_m.to(device)], te_fids, frame_paths, device, include_hd95=True)
    del refit_m, s_dev
    gc.collect()

    ens_gpu = []
    for cp in ckpt_paths:
        mm = _build_acdc_unet(use_imagenet=False, device=None)
        mm.load_state_dict(torch.load(cp, map_location="cpu")["state_dict"])
        ens_gpu.append(mm.to(device))
    ens_res = evaluate_acdc_3d(ens_gpu, te_fids, frame_paths, device, include_hd95=True)

    res_df = pd.DataFrame([
        {"model": f"SMP_25D_ACDC_4Class_{args.n_folds}Fold_Ensemble", **ens_res},
        {"model": "SMP_25D_ACDC_4Class_FullDev_Refit", **refit_res},
    ])
    res_df.to_csv(reports_dir / "acdc_benchmark.csv", index=False)
    save_json(
        {
            "cv_mean_dice": cv_mean,
            "cv_mean_dice_std": cv_std,
            "fold_dices": fold_dices,
            "optimal_epochs": opt_epochs,
            "dev_patients": int(len(dev_pids)),
            "locked_test_patients": int(te_df["patient_id"].nunique()),
            "locked_test_frames": int(len(te_fids)),
        },
        reports_dir / "acdc_cv_summary.json",
    )
    print("\n=== Locked Untouched Test Benchmark (ACDC 4-Class Cardiac MRI) ===")
    print(res_df.to_string(index=False))


if __name__ == "__main__":
    main()
