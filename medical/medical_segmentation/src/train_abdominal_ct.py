"""Stage 4: 3D Abdominal Multi-Organ CT Segmentation (MSD Task09_Spleen / Task03_Liver).

Pipeline:
1. Downloads & extracts MSD Task09_Spleen (default) or Task03_Liver into /tmp/msd_abdominal/.
2. Locks 15% unseen Test patients upfront (zero leakage).
3. Computes Train-only EDA on Dev patients (voxel imbalance, slice counts, empty masks).
4. Applies soft-tissue HU windowing [-150, 250] -> [-1.0, 1.0] and pre-caches 2.5D float32
   volumes into /tmp/msd_abdominal_cache/ for fast DataLoader I/O (num_workers=4 on CUDA).
5. Benchmarks Prebuilt Zero-Shot baselines (TotalSegmentator, MONAI spleen_ct_segmentation)
   against 5-Fold Patient-Grouped CV + Full-Dev Refit using 2.5D SMP U-Net (ResNet34 + scSE).
"""

from __future__ import annotations

import argparse
import os
import tarfile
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

ABDOMINAL_TASKS: Dict[str, Dict[str, str]] = {
    "spleen": {
        "folder": "Task09_Spleen",
        "gdrive_id": "1jzeNU1EKnK81PyTsrx0ujfNl-t0Jo8uE",
        "roi": "spleen",
    },
    "liver": {
        "folder": "Task03_Liver",
        "gdrive_id": "1jyVGUGyxKBXV6_9ivuZapQS8eUJXCIpu",
        "lits_gdrive_folder": "0B0vscETPGI1-Q1h1WFdEM2FHSUE",
        "roi": "liver",
    },
}


def window_abdominal_ct(vol_hwd: np.ndarray, hu_min: float = -150.0, hu_max: float = 250.0) -> np.ndarray:
    """Deterministic Soft-Tissue Abdominal CT HU window [-150, 250] -> [-1.0, 1.0]."""
    clipped = np.clip(vol_hwd.astype(np.float32), hu_min, hu_max)
    norm = ((clipped - hu_min) / (hu_max - hu_min)) * 2.0 - 1.0
    return norm.astype(np.float32)


def generate_synthetic_abdominal(
    out_dir: Path, n_vols: int = 14, shape: Tuple[int, int, int] = (64, 64, 24), seed: int = 42
) -> Path:
    """Generate synthetic 3D Abdominal CT NIfTI volumes + organ masks for offline testing."""
    rng = np.random.default_rng(seed)
    img_dir = out_dir / "imagesTr"
    lbl_dir = out_dir / "labelsTr"
    img_dir.mkdir(parents=True, exist_ok=True)
    lbl_dir.mkdir(parents=True, exist_ok=True)

    h, w, d = shape
    yy, xx, zz = np.ogrid[:h, :w, :d]
    affine = np.eye(4, dtype=np.float32)

    for i in range(n_vols):
        pid = f"abd_{i:03d}"
        vol = rng.normal(loc=-80.0, scale=25.0, size=shape).astype(np.float32)
        cx = int(rng.integers(w // 3, (2 * w) // 3))
        cy = int(rng.integers(h // 3, (2 * h) // 3))
        cz = int(rng.integers(d // 3, (2 * d) // 3))
        rx, ry, rz = max(4, w // 7), max(4, h // 7), max(3, d // 5)
        organ = (((xx - cx) / rx) ** 2 + ((yy - cy) / ry) ** 2 + ((zz - cz) / rz) ** 2) <= 1.0
        vol[organ] = rng.normal(loc=55.0, scale=12.0, size=int(organ.sum())).astype(np.float32)
        lbl = organ.astype(np.uint8)

        nib.save(nib.Nifti1Image(vol, affine), str(img_dir / f"{pid}.nii.gz"))
        nib.save(nib.Nifti1Image(lbl, affine), str(lbl_dir / f"{pid}.nii.gz"))
    return out_dir


def resolve_or_download_abdominal_dir(task: str = "spleen") -> Path:
    """Locate local/Kaggle MSD or LiTS abdominal directory, or download directly on Kaggle into /tmp."""
    cfg = ABDOMINAL_TASKS[task]
    folder = cfg["folder"]
    here = Path(__file__).resolve().parent.parent

    # 1. Check Kaggle mounted datasets first (0 download time)
    kaggle_input = Path("/kaggle/input")
    if kaggle_input.exists():
        if task == "liver":
            lits_dir = kaggle_input / "liver-tumor-segmentation"
            if lits_dir.exists() and any(lits_dir.rglob("segmentation-*.nii*")):
                return lits_dir
            for p in kaggle_input.iterdir():
                if p.is_dir() and any(p.rglob("volume-*.nii*")) and any(p.rglob("segmentation-*.nii*")):
                    return p
        for p in kaggle_input.rglob(folder):
            if (p / "imagesTr").exists() and (p / "labelsTr").exists():
                return p

    # 2. Check local / /tmp caches
    for c in (
        here / "data" / folder,
        here / "data" / "lits",
        here.parent / "data" / "msd" / folder,
        Path("/tmp/msd_abdominal") / folder,
        Path("/tmp/msd_abdominal") / "lits",
    ):
        if (c / "imagesTr").exists() and (c / "labelsTr").exists():
            return c
        if task == "liver" and c.exists() and any(c.rglob("volume-*.nii*")) and any(c.rglob("segmentation-*.nii*")):
            return c

    import gdown

    dl_root = Path("/tmp/msd_abdominal")
    dl_root.mkdir(parents=True, exist_ok=True)
    if task == "liver" and "lits_gdrive_folder" in cfg:
        lits_out = dl_root / "lits"
        lits_out.mkdir(parents=True, exist_ok=True)
        print(f"Downloading LiTS Liver dataset from Google Drive folder into {lits_out} ...")
        try:
            gdown.download_folder(id=cfg["lits_gdrive_folder"], output=str(lits_out), quiet=False, use_cookies=False)
            if any(lits_out.rglob("volume-*.nii*")) and any(lits_out.rglob("segmentation-*.nii*")):
                return lits_out
        except Exception as e:
            print(f"[Liver] Google Drive folder download fallback to MSD Task03_Liver: {e}")

    tar_p = dl_root / f"{folder}.tar"
    if not tar_p.exists():
        print(f"Downloading {folder}.tar to {tar_p} ...")
        gdown.download(id=cfg["gdrive_id"], output=str(tar_p), quiet=False)
    print(f"Extracting {tar_p} ...")
    with tarfile.open(tar_p, "r") as tf:
        tf.extractall(dl_root)
    tar_p.unlink(missing_ok=True)
    return dl_root / folder


def collect_abdominal_volumes(task_dir: Path) -> pd.DataFrame:
    """Collect paired (image_path, label_path) records for both MSD and LiTS directory layouts."""
    rows = []
    if (task_dir / "imagesTr").exists() and (task_dir / "labelsTr").exists():
        imgs = sorted([p for p in (task_dir / "imagesTr").glob("*.nii*") if not p.name.startswith("._")])
        lbls = {p.name: p for p in (task_dir / "labelsTr").glob("*.nii*") if not p.name.startswith("._")}
        for ip in imgs:
            if ip.name in lbls:
                pid = ip.name.replace(".nii.gz", "").replace(".nii", "")
                rows.append({"patient_id": pid, "image_path": str(ip), "label_path": str(lbls[ip.name])})
        return pd.DataFrame(rows)

    # LiTS format: volume-<id>.nii* and segmentation-<id>.nii*
    vol_map: Dict[str, Path] = {}
    seg_map: Dict[str, Path] = {}
    for p in sorted(task_dir.rglob("*.nii*")):
        if p.name.startswith("._"):
            continue
        stem = p.name.replace(".nii.gz", "").replace(".nii", "")
        if stem.startswith("volume-"):
            vol_map[stem.split("volume-", 1)[1]] = p
        elif stem.startswith("segmentation-"):
            seg_map[stem.split("segmentation-", 1)[1]] = p

    for vid in sorted(vol_map.keys(), key=lambda x: (len(x), x)):
        if vid in seg_map:
            rows.append(
                {
                    "patient_id": f"lits_{vid}",
                    "image_path": str(vol_map[vid]),
                    "label_path": str(seg_map[vid]),
                }
            )
    return pd.DataFrame(rows)


def split_abdominal_patients(
    df: pd.DataFrame, test_size: float = 0.15, seed: int = 42
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Hold out 15% unseen Test patients upfront; return (dev_df, locked_test_df)."""
    dev_df, te_df = train_test_split(df, test_size=test_size, random_state=seed)
    assert set(dev_df["patient_id"]).isdisjoint(set(te_df["patient_id"]))
    return dev_df.reset_index(drop=True), te_df.reset_index(drop=True)


def compute_dev_only_eda(dev_df: pd.DataFrame, n_locked_test: int) -> Dict[str, Any]:
    """Compute train-only EDA (voxel imbalance, slice counts, empty masks) strictly on Dev patients."""
    total_voxels, fg_voxels, total_slices, fg_slices, empty_vols = 0, 0, 0, 0, 0
    for _, row in dev_df.iterrows():
        lbl = nib.load(row["label_path"]).get_fdata() > 0
        v_tot = int(lbl.size)
        v_fg = int(lbl.sum())
        total_voxels += v_tot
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


def precache_25d_abdominal_slices(
    df: pd.DataFrame,
    cache_dir: Path,
    img_size: int = 256,
    organ_sample_ratio: float = 0.80,
    seed: int = 42,
) -> Tuple[pd.DataFrame, Dict[str, Tuple[str, str]]]:
    """Pre-cache HU-windowed [-150, 250] float32 volumes once to cache_dir.
    Applies ~80% organ-centered slice sampling for imbalanced training efficiency.
    """
    cache_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    slice_rows: List[Dict[str, Any]] = []
    vol_paths: Dict[str, Tuple[str, str]] = {}

    neg_per_pos = max(0.05, (1.0 - organ_sample_ratio) / max(organ_sample_ratio, 1e-6))

    for _, row in df.iterrows():
        pid = row["patient_id"]
        v_npy = cache_dir / f"{pid}_vol.npy"
        l_npy = cache_dir / f"{pid}_lbl.npy"
        if not (v_npy.exists() and l_npy.exists()):
            vol = nib.load(row["image_path"]).get_fdata()
            lbl = (nib.load(row["label_path"]).get_fdata() > 0).astype(np.uint8)
            vol_w = window_abdominal_ct(vol)
            if vol_w.shape[0] != img_size or vol_w.shape[1] != img_size:
                d = vol_w.shape[2]
                v_rs = np.zeros((img_size, img_size, d), dtype=np.float32)
                l_rs = np.zeros((img_size, img_size, d), dtype=np.uint8)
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
            np.save(v_npy, vol_w)
            np.save(l_npy, lbl)

        lbl_arr = np.load(l_npy)
        vol_paths[pid] = (str(v_npy), str(l_npy))
        d = lbl_arr.shape[2]
        pos_zs = [z for z in range(d) if lbl_arr[:, :, z].sum() > 0]
        neg_zs = [z for z in range(d) if lbl_arr[:, :, z].sum() == 0]

        for z in pos_zs:
            slice_rows.append({"patient_id": pid, "z": z, "has_fg": 1, "v_npy": str(v_npy), "l_npy": str(l_npy)})

        n_neg_keep = min(len(neg_zs), max(1, int(round(len(pos_zs) * neg_per_pos)))) if neg_zs else 0
        if n_neg_keep > 0:
            chosen_neg = rng.choice(neg_zs, size=n_neg_keep, replace=False)
            for z in chosen_neg:
                slice_rows.append(
                    {"patient_id": pid, "z": int(z), "has_fg": 0, "v_npy": str(v_npy), "l_npy": str(l_npy)}
                )

    return pd.DataFrame(slice_rows), vol_paths


class Abdominal25DSliceDataset(Dataset):
    """Returns (3, H, W) = [z-1, z, z+1] soft-tissue HU-windowed slices + (1, H, W) mask."""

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
        return smp.Unet(
            encoder_name="resnet34", encoder_weights=w, decoder_attention_type="scse", in_channels=3, classes=1
        )
    except Exception:
        return smp.Unet(
            encoder_name="resnet34", encoder_weights=None, decoder_attention_type="scse", in_channels=3, classes=1
        )


@torch.no_grad()
def predict_patient_3d_probs(
    models: List[nn.Module], v_npy: str, device: torch.device, batch_size: int = 32
) -> np.ndarray:
    """Predict full 3D probability volume (H, W, D) across all axial slices."""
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


def _score_3d_predictions(pred_vols: List[np.ndarray], gt_vols: List[np.ndarray], include_hd95: bool = True) -> Dict[str, float]:
    ds, ious, ps, rs, hd95s = [], [], [], [], []
    for pb, gv in zip(pred_vols, gt_vols):
        inter = float(np.logical_and(pb, gv).sum())
        union = float(np.logical_or(pb, gv).sum())
        denom = float(pb.sum() + gv.sum())
        ds.append((2.0 * inter) / max(denom, 1e-8) if denom > 0 else 1.0)
        ious.append(inter / max(union, 1e-8) if union > 0 else 1.0)
        ps.append(inter / max(float(pb.sum()), 1e-8) if pb.sum() > 0 else (1.0 if gv.sum() == 0 else 0.0))
        rs.append(inter / max(float(gv.sum()), 1e-8) if gv.sum() > 0 else 1.0)
        if include_hd95:
            # Slice-wise or 3D HD95 on foreground axial extent for speed
            hd95s.append(compute_hd95(pb, gv))
    out = {
        "dice_mean": round(float(np.mean(ds)), 4),
        "iou_mean": round(float(np.mean(ious)), 4),
        "precision_mean": round(float(np.mean(ps)), 4),
        "recall_mean": round(float(np.mean(rs)), 4),
    }
    if include_hd95:
        out["hd95_px_mean"] = round(float(np.mean(hd95s)), 2)
    return out


def evaluate_patients_3d(
    models: List[nn.Module],
    patient_ids: List[str],
    vol_paths: Dict[str, Tuple[str, str]],
    device: torch.device,
    thresholds: Tuple[float, ...] = (0.35, 0.45, 0.50, 0.55, 0.65),
    fixed_thr: Optional[float] = None,
    include_hd95: bool = False,
) -> Tuple[Dict[str, Any], float]:
    probs_vols, gt_vols = [], []
    for pid in patient_ids:
        v_p, l_p = vol_paths[pid]
        probs_vols.append(predict_patient_3d_probs(models, v_p, device))
        gt_vols.append(np.load(l_p) > 0)

    if fixed_thr is None:
        best_thr, best_d = 0.5, -1.0
        for t in thresholds:
            sc = _score_3d_predictions([pv >= t for pv in probs_vols], gt_vols, include_hd95=False)
            if sc["dice_mean"] > best_d:
                best_d = sc["dice_mean"]
                best_thr = t
    else:
        best_thr = fixed_thr

    final_sc = _score_3d_predictions([pv >= best_thr for pv in probs_vols], gt_vols, include_hd95=include_hd95)
    return {"n_patients": len(patient_ids), "threshold": round(best_thr, 2), **final_sc}, best_thr


def evaluate_prebuilt_baselines(
    te_df: pd.DataFrame, task: str, img_size: int
) -> List[Dict[str, Any]]:
    """Evaluate Prebuilt Zero-Shot models (TotalSegmentator + MONAI Spleen Bundle) on locked Test patients."""
    results: List[Dict[str, Any]] = []
    roi = ABDOMINAL_TASKS[task]["roi"]
    gt_vols_orig = [(nib.load(r["label_path"]).get_fdata() > 0) for _, r in te_df.iterrows()]

    # 1. TotalSegmentator
    try:
        from totalsegmentator.python_api import totalsegmentator  # type: ignore

        preds_ts = []
        tmp_out = Path("/tmp/msd_abdominal_totalseg")
        tmp_out.mkdir(parents=True, exist_ok=True)
        for _, row in te_df.iterrows():
            out_nii = tmp_out / f"{row['patient_id']}_{roi}.nii.gz"
            totalsegmentator(row["image_path"], str(out_nii), task="total", roi_subset=[roi], fast=True, quiet=True)
            preds_ts.append(nib.load(str(out_nii)).get_fdata() > 0)
        sc = _score_3d_predictions(preds_ts, gt_vols_orig, include_hd95=True)
        results.append({"model": f"Prebuilt_TotalSegmentator_{roi}", "n_patients": len(te_df), "threshold": 0.5, **sc})
    except Exception as e:
        print(f"[Prebuilt] TotalSegmentator skipped/unavailable: {e}")

    # 2. MONAI spleen_ct_segmentation bundle (Spleen only)
    if task == "spleen":
        try:
            import monai.bundle  # type: ignore

            bundle_dir = Path("/tmp/monai_bundles")
            bundle_dir.mkdir(parents=True, exist_ok=True)
            monai.bundle.download(name="spleen_ct_segmentation", bundle_dir=str(bundle_dir))
            model_dir = bundle_dir / "spleen_ct_segmentation"
            cfg_parser = monai.bundle.ConfigParser()
            cfg_parser.read_config(str(model_dir / "configs" / "inference.json"))
            net = cfg_parser.get_parsed_content("network_def")
            ckpt = torch.load(str(model_dir / "models" / "model.pt"), map_location="cpu")
            net.load_state_dict(ckpt)
            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            net = net.to(device).eval()

            from monai.inferers import sliding_window_inference

            preds_mb = []
            with torch.no_grad():
                for _, row in te_df.iterrows():
                    vol = nib.load(row["image_path"]).get_fdata().astype(np.float32)
                    # Standard MONAI spleen bundle intensity scaling [-57, 164] -> [0, 1]
                    vol_n = np.clip((vol + 57.0) / (164.0 + 57.0), 0.0, 1.0)
                    inp = torch.from_numpy(vol_n[None, None, ...]).to(device)
                    out = sliding_window_inference(inp, roi_size=(96, 96, 96), sw_batch_size=2, predictor=net)
                    pred = (torch.argmax(out, dim=1)[0].cpu().numpy() > 0)
                    preds_mb.append(pred)
            sc = _score_3d_predictions(preds_mb, gt_vols_orig, include_hd95=True)
            results.append({"model": "Prebuilt_MONAI_SpleenBundle", "n_patients": len(te_df), "threshold": 0.5, **sc})
        except Exception as e:
            print(f"[Prebuilt] MONAI spleen_ct_segmentation skipped/unavailable: {e}")

    return results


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
    criterion = DiceFocalLoss(sigmoid=True)
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(epochs, 1), eta_min=1e-5)
    use_amp = device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    ds_tr = Abdominal25DSliceDataset(slice_df_tr, is_train=True, seed=seed)
    gen = torch.Generator().manual_seed(seed)
    n_workers = 4 if device.type == "cuda" else 0
    loader = DataLoader(
        ds_tr,
        batch_size=batch_size,
        shuffle=True,
        num_workers=n_workers,
        worker_init_fn=seed_worker,
        generator=gen,
        pin_memory=(device.type == "cuda"),
    )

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
            metrics, thr = evaluate_patients_3d([model], val_pids, vol_paths, device, include_hd95=False)
            print(f"[{tag}] Epoch {ep:02d}/{epochs:02d} | tr_loss={loss_sum / max(seen, 1):.4f} | val_3D_Dice={metrics['dice_mean']:.4f}")
            if metrics["dice_mean"] > best_dice:
                best_dice = metrics["dice_mean"]
                best_epoch = ep
                best_thr = thr
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        elif val_pids is None and (ep % eval_every == 0 or ep == epochs):
            print(f"[{tag}] Epoch {ep:02d}/{epochs:02d} | tr_loss={loss_sum / max(seen, 1):.4f} (Full Dev Refit)")

    if val_pids is not None:
        model.load_state_dict(best_state)
    return model, best_epoch, best_dice, best_thr


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", choices=list(ABDOMINAL_TASKS.keys()), default="spleen")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--img-size", type=int, default=256)
    parser.add_argument("--n-folds", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--synthetic-smoke", action="store_true")
    parser.add_argument("--skip-prebuilt", action="store_true")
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
        generate_synthetic_abdominal(root / "data" / "synthetic_abdominal", n_vols=14, shape=(64, 64, 24), seed=args.seed)
        if args.synthetic_smoke
        else resolve_or_download_abdominal_dir(args.task)
    )
    df_all = collect_abdominal_volumes(task_dir)
    dev_df, te_df = split_abdominal_patients(df_all, test_size=0.15, seed=args.seed)
    assert set(dev_df["patient_id"]).isdisjoint(set(te_df["patient_id"]))

    eda_summary = compute_dev_only_eda(dev_df, n_locked_test=len(te_df))
    eda_summary["task"] = args.task
    save_json(eda_summary, reports_dir / "abdominal_eda_summary.json")
    print("[1/5] Dev-Only EDA:", eda_summary)

    cache_dir = (
        root / "data" / f"synthetic_abdominal_{args.task}_cache"
        if args.synthetic_smoke
        else Path(f"/tmp/msd_abdominal_cache/{args.task}")
    )
    print(f"[2/5] Pre-caching HU-windowed [-150, 250] 2.5D CT slices ({args.img_size}x{args.img_size})...")
    slice_all, vol_paths = precache_25d_abdominal_slices(df_all, cache_dir=cache_dir, img_size=args.img_size, seed=args.seed)

    dev_pids = dev_df["patient_id"].to_numpy()
    te_pids = te_df["patient_id"].tolist()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_imagenet = not args.no_imagenet_weights

    # 3. Prebuilt Zero-Shot Baselines (on locked Test)
    prebuilt_rows: List[Dict[str, Any]] = []
    if not args.skip_prebuilt:
        print(f"[3/5] Evaluating Prebuilt Zero-Shot Baselines on {len(te_pids)} locked Test patients...")
        prebuilt_rows = evaluate_prebuilt_baselines(te_df, args.task, args.img_size)
    else:
        print("[3/5] Skipping Prebuilt Zero-Shot Baselines (--skip-prebuilt).")

    # 4. Strict Patient-Grouped K-Fold CV on Dev patients
    print(f"[4/5] Running {args.n_folds}-Fold Patient-Grouped CV (SMP 2.5D U-Net ResNet34+scSE)...")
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
        torch.save({"state_dict": m_f.state_dict()}, models_dir / f"abdominal_{args.task}_unet_fold{f_idx}.pt")

    cv_mean = round(float(np.mean(fold_dices)), 4)
    cv_std = round(float(np.std(fold_dices)), 4)
    opt_epochs = max(1, int(round(float(np.median(fold_epochs)))))
    opt_thr = round(float(np.mean(fold_thrs)), 2)
    print(f"CV Patient-Level 3D Dice: {cv_mean:.4f} +/- {cv_std:.4f} | Optimal epochs={opt_epochs} | thr={opt_thr}")

    # 5. Full-Dev Refit + Single Locked Test Evaluation
    print(f"[5/5] Refitting on ALL {len(dev_pids)} Dev patients for {opt_epochs} epochs & evaluating ONCE on {len(te_pids)} locked Test patients...")
    s_dev = slice_all.loc[slice_all["patient_id"].isin(set(dev_pids.tolist()))].copy()
    refit_model, _, _, _ = train_fold(
        s_dev, None, vol_paths, opt_epochs, args.batch_size, device, use_imagenet, args.seed + 99, "FullDev_Refit"
    )
    torch.save({"state_dict": refit_model.state_dict()}, models_dir / f"abdominal_{args.task}_unet_fulldev_refit.pt")

    dev_fold_gpu = [m.to(device) for m in fold_models]
    ens_res, _ = evaluate_patients_3d(dev_fold_gpu, te_pids, vol_paths, device, fixed_thr=opt_thr, include_hd95=True)
    refit_res, _ = evaluate_patients_3d([refit_model.to(device)], te_pids, vol_paths, device, fixed_thr=opt_thr, include_hd95=True)

    rows = prebuilt_rows + [
        {"model": f"SMP_25D_UNet_{args.n_folds}Fold_Ensemble", **ens_res},
        {"model": "SMP_25D_UNet_FullDev_Refit", **refit_res},
    ]
    res_df = pd.DataFrame(rows)
    res_df.to_csv(reports_dir / "abdominal_benchmark.csv", index=False)
    save_json(
        {
            "task": args.task,
            "cv_dice_mean": cv_mean,
            "cv_dice_std": cv_std,
            "fold_dices": fold_dices,
            "optimal_epochs": opt_epochs,
            "optimal_thr": opt_thr,
            "dev_patients": int(len(dev_pids)),
            "locked_test_patients": int(len(te_pids)),
        },
        reports_dir / "abdominal_cv_summary.json",
    )
    print(f"\n=== Locked Untouched Test Benchmark ({ABDOMINAL_TASKS[args.task]['folder']}) ===")
    print(res_df.to_string(index=False))


if __name__ == "__main__":
    main()
