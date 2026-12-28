"""Stage 5 v3: Multi-Centre, Multi-Vendor Cardiac MRI Segmentation (M&Ms Challenge).

Classes (canonicalized to match ACDC Stage 5 v2):
    0 = Background
    1 = Right Ventricle (RV)
    2 = Myocardium (MYO)
    3 = Left Ventricle (LV)

NOTE ON LABEL MAPPING:
    Official M&Ms masks use: 1=LV, 2=MYO, 3=RV.
    Official ACDC masks use: 1=RV, 2=MYO, 3=LV.
    By default (--label-order mnms), this script remaps 1<->3 so checkpoints are
    100% compatible with ACDC Stage 5 v2 (train_cardiac_acdc.py).

Sources (0 bytes required locally):
    1. Mounted Kaggle Dataset (/kaggle/input/...)
    2. Direct Google Drive folder download via gdown (default ID: 1Tpnjqrhd4SwILQ7znJNMhjPHyRyFVRNN)

OOM-Safe Kaggle Design:
    - float16 /tmp/mnms_cache/ pre-caching (only annotated ED/ES 3D frames extracted from 4D NIfTI)
    - mmap_mode="r", num_workers=0, disk-backed fold checkpoints, streaming 3D evaluation
    - AMP + GradScaler + clip_grad_norm_(1.0) + nn.DataParallel on T4 x2 when available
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

DEFAULT_MNMS_GDRIVE_FOLDER = "1Tpnjqrhd4SwILQ7znJNMhjPHyRyFVRNN"


def normalize_mnms_mri(vol_hwd: np.ndarray) -> np.ndarray:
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


def canonicalize_cardiac_labels(lbl: np.ndarray, label_order: str = "mnms") -> np.ndarray:
    """Map mask labels to canonical ACDC order: 0=Bg, 1=RV, 2=MYO, 3=LV."""
    arr = np.clip(np.rint(lbl), 0, 3).astype(np.uint8)
    if label_order == "mnms":
        out = np.zeros_like(arr, dtype=np.uint8)
        out[arr == 3] = 1  # M&Ms RV (3) -> canonical RV (1)
        out[arr == 2] = 2  # MYO stays 2
        out[arr == 1] = 3  # M&Ms LV (1) -> canonical LV (3)
        return out
    return arr


def generate_synthetic_mnms(
    out_dir: Path, n_patients: int = 12, shape: Tuple[int, int, int, int] = (64, 64, 10, 6), seed: int = 42
) -> Path:
    """Generate synthetic 4D M&Ms cine-MRI scans (1=LV, 2=MYO, 3=RV) + metadata CSV."""
    rng = np.random.default_rng(seed)
    h, w, d, t = shape
    yy, xx = np.ogrid[:h, :w]
    affine = np.eye(4, dtype=np.float32)
    vendors = ["A", "B", "C", "D"]
    csv_rows: List[Dict[str, Any]] = []

    for i in range(n_patients):
        pid = f"MNMS{i:03d}"
        split = "Training" if i < int(n_patients * 0.75) else "Testing"
        vendor = vendors[i % len(vendors)]
        pdir = out_dir / split / "Labeled" / pid if split == "Training" else out_dir / split / pid
        pdir.mkdir(parents=True, exist_ok=True)

        vol4d = np.clip(rng.normal(35.0, 12.0, size=shape), 0.0, 250.0).astype(np.float32)
        gt4d = np.zeros(shape, dtype=np.uint8)
        ed_idx, es_idx = 0, t // 2
        cx, cy = w // 2, h // 2
        dist2 = (xx - cx) ** 2 + (yy - cy) ** 2

        for f_idx, r_lv in ((ed_idx, 9), (es_idx, 6)):
            lv_2d = dist2 <= r_lv**2
            myo_2d = np.logical_and(dist2 > r_lv**2, dist2 <= (r_lv + 4) ** 2)
            rv_2d = np.logical_and(((xx - (cx + 12)) / 6.0) ** 2 + ((yy - cy) / 8.0) ** 2 <= 1.0, ~myo_2d)
            for z in range(1, d - 1):
                # Store in native M&Ms convention: 1=LV, 2=MYO, 3=RV
                gt4d[:, :, z, f_idx][lv_2d] = 1
                gt4d[:, :, z, f_idx][myo_2d] = 2
                gt4d[:, :, z, f_idx][rv_2d] = 3
                vol4d[:, :, z, f_idx][lv_2d] = rng.normal(155.0, 15.0, size=int(lv_2d.sum())).astype(np.float32)
                vol4d[:, :, z, f_idx][myo_2d] = rng.normal(85.0, 12.0, size=int(myo_2d.sum())).astype(np.float32)
                vol4d[:, :, z, f_idx][rv_2d] = rng.normal(135.0, 15.0, size=int(rv_2d.sum())).astype(np.float32)

        nib.save(nib.Nifti1Image(vol4d, affine), str(pdir / f"{pid}_sa.nii.gz"))
        nib.save(nib.Nifti1Image(gt4d, affine), str(pdir / f"{pid}_sa_gt.nii.gz"))
        csv_rows.append({"External code": pid, "VendorName": vendor, "Vendor": vendor, "ED": ed_idx, "ES": es_idx})

    pd.DataFrame(csv_rows).to_csv(out_dir / "mnms_dataset_information.csv", index=False)
    return out_dir


def resolve_mnms_dir(gdrive_folder_id: str = DEFAULT_MNMS_GDRIVE_FOLDER, data_dir: Optional[str] = None) -> Path:
    """Resolve M&Ms data from explicit path, /kaggle/input/, local cache, or Google Drive via gdown."""
    if data_dir and Path(data_dir).exists():
        return Path(data_dir)

    kaggle_input = Path("/kaggle/input")
    if kaggle_input.exists():
        for p in sorted(kaggle_input.rglob("*_sa_gt.nii*")):
            if not p.name.startswith("._"):
                # Return the dataset root under /kaggle/input/ so CSV + all splits are visible
                rel = p.relative_to(kaggle_input)
                return kaggle_input / rel.parts[0]

    for c in (Path(__file__).resolve().parent.parent / "data" / "mnms_dataset", Path("/tmp/mnms_dataset")):
        if c.exists() and any(c.rglob("*_sa_gt.nii*")):
            return c

    import gdown

    dl_dir = Path("/tmp/mnms_dataset")
    dl_dir.mkdir(parents=True, exist_ok=True)
    print(f"Downloading M&Ms folder ({gdrive_folder_id}) into {dl_dir} ...")
    try:
        gdown.download_folder(
            id=gdrive_folder_id,
            output=str(dl_dir),
            quiet=False,
            use_cookies=False,
            remaining_ok=True,
            resume=True,
        )
    except Exception as e:
        raise RuntimeError(
            f"Google Drive download via gdown failed: {e}\n"
            "Fix options (recommended: Option 1):\n"
            "  1) Run colab_upload_mnms_to_kaggle.ipynb on Colab (CPU) to push the labeled M&Ms files\n"
            "     straight from Google Drive to a private Kaggle Dataset, then attach it under Add Input.\n"
            "     (Once attached in /kaggle/input/, gdown is skipped completely.)\n"
            "  2) Ensure Drive folder is shared as 'Anyone with the link -> Viewer' (not just a single file)."
        ) from e
    if not any(dl_dir.rglob("*_sa_gt.nii*")):
        raise RuntimeError(
            "No *_sa_gt.nii* files found after gdown. Ensure the Drive folder is shared as "
            "'Anyone with the link can view' or mount it via /kaggle/input/."
        )
    return dl_dir


def _load_mnms_metadata(root_dir: Path) -> Dict[str, Dict[str, Any]]:
    """Find and parse M&Ms metadata CSV if present."""
    meta: Dict[str, Dict[str, Any]] = {}
    csvs = sorted([p for p in root_dir.rglob("*.csv") if not p.name.startswith("._")])
    for cp in csvs:
        try:
            df = pd.read_csv(cp)
        except Exception:
            continue
        id_col = next((c for c in ("External code", "patient_id", "ID", "Subject") if c in df.columns), None)
        if not id_col:
            continue
        vendor_col = next((c for c in ("Vendor", "VendorName", "vendor") if c in df.columns), None)
        ed_col = next((c for c in ("ED", "ed") if c in df.columns), None)
        es_col = next((c for c in ("ES", "es") if c in df.columns), None)
        for _, r in df.iterrows():
            pid = str(r[id_col]).strip()
            meta[pid] = {
                "vendor": str(r[vendor_col]).strip() if vendor_col and pd.notna(r[vendor_col]) else "UNKNOWN",
                "ed": int(r[ed_col]) if ed_col and pd.notna(r[ed_col]) else None,
                "es": int(r[es_col]) if es_col and pd.notna(r[es_col]) else None,
            }
        if meta:
            break
    return meta


def collect_mnms_scans(root_dir: Path) -> pd.DataFrame:
    """Pair every *_sa.nii(.gz) with *_sa_gt.nii(.gz) and attach Vendor/Split/ED/ES metadata."""
    meta = _load_mnms_metadata(root_dir)
    pat = re.compile(r"^(.+)_sa\.nii(\.gz)?$")
    rows: List[Dict[str, Any]] = []

    for p in sorted(root_dir.rglob("*.nii*")):
        if p.name.startswith("._") or "_gt." in p.name:
            continue
        m = pat.match(p.name)
        if not m:
            continue
        pid, ext = m.group(1), m.group(2) or ""
        gt_path = p.parent / f"{pid}_sa_gt.nii{ext}"
        if not gt_path.exists():
            continue
        parts_low = {pt.lower() for pt in p.parts}
        if "testing" in parts_low:
            split = "testing"
        elif "validation" in parts_low:
            split = "validation"
        else:
            split = "training"
        info = meta.get(pid, {})
        rows.append(
            {
                "patient_id": pid,
                "split": split,
                "vendor": info.get("vendor", "UNKNOWN"),
                "ed": info.get("ed"),
                "es": info.get("es"),
                "image_path": str(p),
                "label_path": str(gt_path),
            }
        )
    return pd.DataFrame(rows)


def split_mnms_patients(df: pd.DataFrame, seed: int = 42) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Use official Testing/Validation as Locked Test if Training exists; else vendor-stratified 15% split."""
    has_tr = (df["split"] == "training").any()
    has_te = (df["split"] == "testing").any()
    if has_tr and has_te:
        dev_df = df.loc[df["split"] != "testing"].reset_index(drop=True)
        te_df = df.loc[df["split"] == "testing"].reset_index(drop=True)
    else:
        strat = df["vendor"] if df["vendor"].nunique() > 1 and df["vendor"].value_counts().min() >= 2 else None
        dev_df, te_df = train_test_split(df, test_size=0.15, random_state=seed, stratify=strat)
        dev_df, te_df = dev_df.reset_index(drop=True), te_df.reset_index(drop=True)
    assert set(dev_df["patient_id"]).isdisjoint(set(te_df["patient_id"]))
    return dev_df, te_df


def _extract_labeled_frames(vol_img: np.ndarray, vol_gt: np.ndarray, ed: Optional[int], es: Optional[int]) -> List[Tuple[str, np.ndarray, np.ndarray]]:
    """Extract only annotated 3D (H, W, D) ED/ES frames from a 3D or 4D cine-MRI volume."""
    if vol_gt.ndim == 3:
        return [("f0", vol_img, vol_gt)]
    t_dim = vol_gt.shape[3]
    cand_indices: List[int] = []
    for idx in (ed, es):
        if idx is not None and 0 <= int(idx) < t_dim and int(idx) not in cand_indices:
            if (vol_gt[:, :, :, int(idx)] > 0).any():
                cand_indices.append(int(idx))
    if not cand_indices:
        for ti in range(t_dim):
            if (vol_gt[:, :, :, ti] > 0).any():
                cand_indices.append(ti)
    return [(f"t{ti:02d}", vol_img[:, :, :, ti], vol_gt[:, :, :, ti]) for ti in cand_indices]


def precache_mnms_25d_slices(
    df: pd.DataFrame, cache_dir: Path, img_size: int = 256, label_order: str = "mnms"
) -> Tuple[pd.DataFrame, Dict[str, Tuple[str, str, str]]]:
    """Pre-cache float16 normalized annotated ED/ES frames once into cache_dir.
    Returns (slice_df, frame_meta[frame_id] = (v_npy, l_npy, vendor)).
    """
    cache_dir.mkdir(parents=True, exist_ok=True)
    slice_rows: List[Dict[str, Any]] = []
    frame_meta: Dict[str, Tuple[str, str, str]] = {}

    for _, row in df.iterrows():
        pid = row["patient_id"]
        vendor = str(row["vendor"])
        ed = None if pd.isna(row["ed"]) else int(row["ed"])
        es = None if pd.isna(row["es"]) else int(row["es"])
        vol_gt = nib.load(row["label_path"]).get_fdata()
        vol_img = nib.load(row["image_path"]).get_fdata()
        frames = _extract_labeled_frames(vol_img, vol_gt, ed, es)

        for tag, img3d, gt3d in frames:
            fid = f"{pid}_{tag}"
            v_npy = cache_dir / f"{fid}_vol.npy"
            l_npy = cache_dir / f"{fid}_lbl.npy"
            if not (v_npy.exists() and l_npy.exists()):
                vol_n = normalize_mnms_mri(img3d)
                lbl = canonicalize_cardiac_labels(gt3d, label_order=label_order)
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
            frame_meta[fid] = (str(v_npy), str(l_npy), vendor)
            for z in range(lbl_arr.shape[2]):
                slice_rows.append(
                    {"frame_id": fid, "patient_id": pid, "vendor": vendor, "z": z, "v_npy": str(v_npy), "l_npy": str(l_npy)}
                )
        del vol_img, vol_gt

    return pd.DataFrame(slice_rows), frame_meta


class MNMS25DSliceDataset(Dataset):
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
                x = np.clip(x * float(self.rng.uniform(0.92, 1.08)), -1.0, 1.0).astype(np.float32)
        return torch.from_numpy(x), torch.from_numpy(y)


def _build_4class_unet(
    use_imagenet: bool = True, init_ckpt: Optional[str] = None, device: Optional[torch.device] = None
) -> nn.Module:
    w = "imagenet" if (use_imagenet and not init_ckpt) else None
    try:
        net = smp.Unet(encoder_name="resnet34", encoder_weights=w, decoder_attention_type="scse", in_channels=3, classes=4)
    except Exception:
        net = smp.Unet(encoder_name="resnet34", encoder_weights=None, decoder_attention_type="scse", in_channels=3, classes=4)
    if init_ckpt and Path(init_ckpt).exists():
        sd = torch.load(init_ckpt, map_location="cpu")
        net.load_state_dict(sd["state_dict"] if isinstance(sd, dict) and "state_dict" in sd else sd)
    if device is not None:
        net = net.to(device)
        if device.type == "cuda" and torch.cuda.device_count() > 1:
            net = nn.DataParallel(net)
    return net


def _unwrap_sd(model: nn.Module) -> Dict[str, Any]:
    raw = model.module if isinstance(model, nn.DataParallel) else model
    return {k: v.detach().cpu().clone() for k, v in raw.state_dict().items()}


@torch.no_grad()
def predict_frame_probs(models: List[nn.Module], v_npy: str, device: torch.device, batch_size: int = 32) -> np.ndarray:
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


def evaluate_mnms_3d(
    models: List[nn.Module],
    frame_ids: List[str],
    frame_meta: Dict[str, Tuple[str, str, str]],
    device: torch.device,
    include_hd95: bool = False,
) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    """Streaming per-frame 4-class evaluation + per-vendor breakdown."""
    per_frame: List[Dict[str, Any]] = []
    for fid in frame_ids:
        v_p, l_p, vendor = frame_meta[fid]
        pv = predict_frame_probs(models, v_p, device)
        pred = np.argmax(pv, axis=0)
        gt = np.load(l_p)
        row: Dict[str, Any] = {"frame_id": fid, "vendor": vendor}
        for c, cname in ((1, "rv"), (2, "myo"), (3, "lv")):
            pb, gv = (pred == c), (gt == c)
            inter = float(np.logical_and(pb, gv).sum())
            denom = float(pb.sum() + gv.sum())
            row[f"dice_{cname}"] = (2.0 * inter) / max(denom, 1e-8) if denom > 0 else 1.0
            if include_hd95:
                row[f"hd95_{cname}"] = compute_hd95(pb, gv)
        row["mean_dice"] = (row["dice_rv"] + row["dice_myo"] + row["dice_lv"]) / 3.0
        per_frame.append(row)
        del pv, pred, gt

    pdf = pd.DataFrame(per_frame)
    summary: Dict[str, Any] = {
        "n_frames": int(len(pdf)),
        "dice_rv": round(float(pdf["dice_rv"].mean()), 4),
        "dice_myo": round(float(pdf["dice_myo"].mean()), 4),
        "dice_lv": round(float(pdf["dice_lv"].mean()), 4),
        "mean_dice": round(float(pdf["mean_dice"].mean()), 4),
    }
    if include_hd95:
        summary["hd95_rv_px"] = round(float(pdf["hd95_rv"].mean()), 2)
        summary["hd95_myo_px"] = round(float(pdf["hd95_myo"].mean()), 2)
        summary["hd95_lv_px"] = round(float(pdf["hd95_lv"].mean()), 2)

    vendor_rows: List[Dict[str, Any]] = []
    for v_name, grp in pdf.groupby("vendor"):
        vendor_rows.append(
            {
                "vendor": str(v_name),
                "n_frames": int(len(grp)),
                "dice_rv": round(float(grp["dice_rv"].mean()), 4),
                "dice_myo": round(float(grp["dice_myo"].mean()), 4),
                "dice_lv": round(float(grp["dice_lv"].mean()), 4),
                "mean_dice": round(float(grp["mean_dice"].mean()), 4),
            }
        )
    return summary, vendor_rows


def train_fold(
    slice_df_tr: pd.DataFrame,
    val_fids: Optional[List[str]],
    frame_meta: Dict[str, Tuple[str, str, str]],
    epochs: int,
    batch_size: int,
    device: torch.device,
    use_imagenet: bool,
    init_ckpt: Optional[str],
    seed: int,
    tag: str,
) -> Tuple[nn.Module, int, float]:
    model = _build_4class_unet(use_imagenet=use_imagenet, init_ckpt=init_ckpt, device=device)
    criterion = DiceFocalLoss(softmax=True, to_onehot_y=True)
    lr = 1e-4 if init_ckpt else 3e-4
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(epochs, 1), eta_min=1e-5)
    use_amp = device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    ds_tr = MNMS25DSliceDataset(slice_df_tr, is_train=True, seed=seed)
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
            m, _ = evaluate_mnms_3d([model], val_fids, frame_meta, device, include_hd95=False)
            print(f"[{tag}] Epoch {ep:02d}/{epochs:02d} | tr_loss={loss_sum / max(seen, 1):.4f} | val_mean={m['mean_dice']:.4f} (RV={m['dice_rv']:.4f}, MYO={m['dice_myo']:.4f}, LV={m['dice_lv']:.4f})")
            if m["mean_dice"] > best_d:
                best_d, best_ep = m["mean_dice"], ep
                best_state = _unwrap_sd(model)
        elif val_fids is None and (ep % eval_every == 0 or ep == epochs):
            print(f"[{tag}] Epoch {ep:02d}/{epochs:02d} | tr_loss={loss_sum / max(seen, 1):.4f} (Full Dev Refit)")

    clean = _build_4class_unet(use_imagenet=False, init_ckpt=None, device=None)
    clean.load_state_dict(best_state if val_fids is not None else _unwrap_sd(model))
    ds_tr._cache.clear()
    del loader, ds_tr, optimizer, scheduler, scaler, model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return clean, best_ep, best_d


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=str, default=None)
    parser.add_argument("--gdrive-folder-id", type=str, default=DEFAULT_MNMS_GDRIVE_FOLDER)
    parser.add_argument("--acdc-ckpt", type=str, default=None, help="Optional ACDC Stage 5 v2 checkpoint for zero-shot eval & fine-tuning.")
    parser.add_argument("--label-order", choices=["mnms", "acdc"], default="mnms")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--img-size", type=int, default=256)
    parser.add_argument("--n-folds", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--eval-only", action="store_true", help="Only run zero-shot evaluation of --acdc-ckpt on M&Ms.")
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
        generate_synthetic_mnms(root / "data" / "synthetic_mnms", n_patients=12, shape=(64, 64, 10, 6), seed=args.seed)
        if args.synthetic_smoke
        else resolve_mnms_dir(args.gdrive_folder_id, args.data_dir)
    )
    df_all = collect_mnms_scans(task_dir)
    dev_df, te_df = split_mnms_patients(df_all, seed=args.seed)
    cache_dir = root / "data" / "synthetic_mnms_cache" if args.synthetic_smoke else Path("/tmp/mnms_cache")
    print(f"[1/4] Pre-caching annotated M&Ms frames ({len(df_all)} patients, label_order={args.label_order})...")
    slice_all, frame_meta = precache_mnms_25d_slices(df_all, cache_dir=cache_dir, img_size=args.img_size, label_order=args.label_order)

    eda = {
        "n_total_patients": int(len(df_all)),
        "n_dev_patients": int(len(dev_df)),
        "n_locked_test_patients": int(len(te_df)),
        "n_cached_frames": int(len(frame_meta)),
        "vendor_counts_dev": {str(k): int(v) for k, v in dev_df["vendor"].value_counts().to_dict().items()},
    }
    save_json(eda, reports_dir / "mnms_eda_summary.json")
    print("[EDA]:", eda)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    te_pids = set(te_df["patient_id"].tolist())
    te_fids = [fid for fid in frame_meta if any(fid.startswith(f"{pid}_") for pid in te_pids)]
    benchmark_rows: List[Dict[str, Any]] = []
    vendor_rows_all: List[Dict[str, Any]] = []

    if args.acdc_ckpt and Path(args.acdc_ckpt).exists():
        print(f"[Zero-Shot] Evaluating ACDC checkpoint {args.acdc_ckpt} on locked M&Ms Test ({len(te_fids)} frames)...")
        acdc_m = _build_4class_unet(use_imagenet=False, init_ckpt=args.acdc_ckpt, device=device)
        zs_res, zs_vendors = evaluate_mnms_3d([acdc_m], te_fids, frame_meta, device, include_hd95=True)
        benchmark_rows.append({"model": "ZeroShot_ACDC_on_MNMS", **zs_res})
        for vr in zs_vendors:
            vendor_rows_all.append({"model": "ZeroShot_ACDC_on_MNMS", **vr})
        del acdc_m
        gc.collect()

    if args.eval_only:
        pd.DataFrame(benchmark_rows).to_csv(reports_dir / "mnms_benchmark.csv", index=False)
        pd.DataFrame(vendor_rows_all).to_csv(reports_dir / "mnms_vendor_breakdown.csv", index=False)
        print(pd.DataFrame(benchmark_rows).to_string(index=False))
        return

    dev_pids = np.array(sorted(dev_df["patient_id"].unique().tolist()))
    use_imagenet = not args.no_imagenet_weights

    print(f"[2/4] Running {args.n_folds}-Fold Patient-Grouped CV on M&Ms (GPUs={torch.cuda.device_count()})...")
    kf = KFold(n_splits=args.n_folds, shuffle=True, random_state=args.seed)
    ckpt_paths: List[Path] = []
    fold_dices, fold_epochs = [], []
    for f_idx, (tr_i, va_i) in enumerate(kf.split(dev_pids), start=1):
        tr_p = set(dev_pids[tr_i].tolist())
        va_p = set(dev_pids[va_i].tolist())
        assert tr_p.isdisjoint(va_p) and tr_p.isdisjoint(te_pids)
        s_tr = slice_all.loc[slice_all["patient_id"].isin(tr_p)].copy()
        va_fids = sorted(slice_all.loc[slice_all["patient_id"].isin(va_p), "frame_id"].unique().tolist())
        m_f, best_ep, best_d = train_fold(
            s_tr, va_fids, frame_meta, args.epochs, args.batch_size, device, use_imagenet, args.acdc_ckpt, args.seed + f_idx, f"Fold{f_idx}"
        )
        cp = models_dir / f"mnms_25d_unet_fold{f_idx}.pt"
        torch.save({"state_dict": m_f.state_dict()}, cp)
        ckpt_paths.append(cp)
        fold_dices.append(best_d)
        fold_epochs.append(best_ep)
        del m_f, s_tr
        gc.collect()

    cv_mean = round(float(np.mean(fold_dices)), 4)
    cv_std = round(float(np.std(fold_dices)), 4)
    opt_epochs = max(1, int(round(float(np.median(fold_epochs)))))

    print(f"[3/4] Refitting on ALL {len(dev_pids)} Dev patients for {opt_epochs} epochs...")
    s_dev = slice_all.loc[slice_all["patient_id"].isin(set(dev_pids.tolist()))].copy()
    refit_m, _, _ = train_fold(s_dev, None, frame_meta, opt_epochs, args.batch_size, device, use_imagenet, args.acdc_ckpt, args.seed + 99, "FullDev_Refit")
    torch.save({"state_dict": refit_m.state_dict()}, models_dir / "mnms_25d_unet_fulldev_refit.pt")
    refit_res, refit_vendors = evaluate_mnms_3d([refit_m.to(device)], te_fids, frame_meta, device, include_hd95=True)
    del refit_m, s_dev
    gc.collect()

    print(f"[4/4] Evaluating {args.n_folds}-Fold Ensemble on locked Test ({len(te_fids)} frames)...")
    ens_gpu = []
    for cp in ckpt_paths:
        mm = _build_4class_unet(use_imagenet=False, init_ckpt=None, device=None)
        mm.load_state_dict(torch.load(cp, map_location="cpu")["state_dict"])
        ens_gpu.append(mm.to(device))
    ens_res, ens_vendors = evaluate_mnms_3d(ens_gpu, te_fids, frame_meta, device, include_hd95=True)

    benchmark_rows.extend([
        {"model": f"SMP_25D_MNMS_4Class_{args.n_folds}Fold_Ensemble", **ens_res},
        {"model": "SMP_25D_MNMS_4Class_FullDev_Refit", **refit_res},
    ])
    for vr in ens_vendors:
        vendor_rows_all.append({"model": f"SMP_25D_MNMS_4Class_{args.n_folds}Fold_Ensemble", **vr})
    for vr in refit_vendors:
        vendor_rows_all.append({"model": "SMP_25D_MNMS_4Class_FullDev_Refit", **vr})

    res_df = pd.DataFrame(benchmark_rows)
    res_df.to_csv(reports_dir / "mnms_benchmark.csv", index=False)
    pd.DataFrame(vendor_rows_all).to_csv(reports_dir / "mnms_vendor_breakdown.csv", index=False)
    save_json(
        {
            "cv_mean_dice": cv_mean,
            "cv_mean_dice_std": cv_std,
            "fold_dices": fold_dices,
            "optimal_epochs": opt_epochs,
            "dev_patients": int(len(dev_pids)),
            "locked_test_patients": int(len(te_df)),
            "locked_test_frames": int(len(te_fids)),
        },
        reports_dir / "mnms_cv_summary.json",
    )
    print("\n=== Locked Untouched Test Benchmark (M&Ms Multi-Vendor Cardiac MRI) ===")
    print(res_df.to_string(index=False))
    print("\n=== Per-Vendor Breakdown ===")
    print(pd.DataFrame(vendor_rows_all).to_string(index=False))


if __name__ == "__main__":
    main()
