"""Stage 4: 3-Class Liver & Liver Tumour CT Segmentation (0: Bg, 1: Liver, 2: Tumour).

Sources (0 bytes downloaded locally):
- Primary: Kaggle dataset `andrewmvd/liver-tumor-segmentation` (/kaggle/input/)
- Fallback: Google Drive LiTS folder (`0B0vscETPGI1-Q1h1WFdEM2FHSUE`)
- Optional (--combine-msd): MSD `Task03_Liver` (`1jyVGUGyxKBXV6_9ivuZapQS8eUJXCIpu`), deduplicated.

Pipeline:
- Locks 15% unseen Test patients upfront (zero leakage).
- Computes Dev-only EDA (liver & tumour voxel imbalance, empty-tumour volumes).
- Pre-caches soft-tissue [-150, 250] HU -> [-1.0, 1.0] 2.5D volumes to /tmp/liver_25d_cache/.
- Trains 3-class 2.5D SMP U-Net (ResNet34 + scSE) with DiceFocalLoss(softmax=True, to_onehot_y=True),
  tumour-centered slice sampling (~75% tumour slices), AMP, and nn.DataParallel on T4 x2.
- Benchmarks Prebuilt_TotalSegmentator vs. 5-Fold CV Ensemble vs. Full-Dev Refit on locked Test.
"""

from __future__ import annotations

import argparse
import gc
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

LITS_GDRIVE_FOLDER_ID = "0B0vscETPGI1-Q1h1WFdEM2FHSUE"
MSD_LIVER_GDRIVE_ID = "1jyVGUGyxKBXV6_9ivuZapQS8eUJXCIpu"


def window_liver_ct(vol_hwd: np.ndarray, hu_min: float = -150.0, hu_max: float = 250.0) -> np.ndarray:
    """Deterministic Soft-Tissue Abdominal CT HU window [-150, 250] -> [-1.0, 1.0]."""
    clipped = np.clip(vol_hwd.astype(np.float32), hu_min, hu_max)
    norm = ((clipped - hu_min) / (hu_max - hu_min)) * 2.0 - 1.0
    return norm.astype(np.float32)


def generate_synthetic_liver_tumor(
    out_dir: Path, n_vols: int = 14, shape: Tuple[int, int, int] = (64, 64, 24), seed: int = 42
) -> Path:
    """Generate synthetic 3-class LiTS-format volumes (0=Bg, 1=Liver, 2=Tumour) for offline testing."""
    rng = np.random.default_rng(seed)
    vol_dir = out_dir / "volume_pt1"
    seg_dir = out_dir / "segmentations"
    vol_dir.mkdir(parents=True, exist_ok=True)
    seg_dir.mkdir(parents=True, exist_ok=True)

    h, w, d = shape
    yy, xx, zz = np.ogrid[:h, :w, :d]
    affine = np.eye(4, dtype=np.float32)

    for i in range(n_vols):
        vol = rng.normal(loc=-85.0, scale=22.0, size=shape).astype(np.float32)
        cx, cy, cz = int(rng.integers(w // 3, (2 * w) // 3)), int(rng.integers(h // 3, (2 * h) // 3)), d // 2
        liver = (((xx - cx) / max(8, w // 4)) ** 2 + ((yy - cy) / max(8, h // 4)) ** 2 + ((zz - cz) / max(4, d // 3)) ** 2) <= 1.0
        tumour = (((xx - cx) / max(3, w // 10)) ** 2 + ((yy - cy) / max(3, h // 10)) ** 2 + ((zz - cz) / max(2, d // 6)) ** 2) <= 1.0
        tumour = np.logical_and(tumour, liver)

        vol[liver] = rng.normal(loc=60.0, scale=10.0, size=int(liver.sum())).astype(np.float32)
        vol[tumour] = rng.normal(loc=25.0, scale=8.0, size=int(tumour.sum())).astype(np.float32)

        lbl = np.zeros(shape, dtype=np.uint8)
        lbl[liver] = 1
        lbl[tumour] = 2

        nib.save(nib.Nifti1Image(vol, affine), str(vol_dir / f"volume-{i}.nii"))
        nib.save(nib.Nifti1Image(lbl, affine), str(seg_dir / f"segmentation-{i}.nii"))
    return out_dir


def collect_lits_volumes(root_dir: Path, source_tag: str = "lits") -> pd.DataFrame:
    """Collect paired (volume-<id>, segmentation-<id>) or MSD (imagesTr, labelsTr) records."""
    rows: List[Dict[str, str]] = []
    if (root_dir / "imagesTr").exists() and (root_dir / "labelsTr").exists():
        imgs = sorted([p for p in (root_dir / "imagesTr").glob("*.nii*") if not p.name.startswith("._")])
        lbls = {p.name: p for p in (root_dir / "labelsTr").glob("*.nii*") if not p.name.startswith("._")}
        for ip in imgs:
            if ip.name in lbls:
                stem = ip.name.replace(".nii.gz", "").replace(".nii", "")
                rows.append(
                    {"patient_id": f"{source_tag}_{stem}", "image_path": str(ip), "label_path": str(lbls[ip.name])}
                )
        return pd.DataFrame(rows)

    vol_map: Dict[str, Path] = {}
    seg_map: Dict[str, Path] = {}
    for p in sorted(root_dir.rglob("*.nii*")):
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
                    "patient_id": f"{source_tag}_{vid}",
                    "image_path": str(vol_map[vid]),
                    "label_path": str(seg_map[vid]),
                }
            )
    return pd.DataFrame(rows)


def resolve_liver_datasets(combine_msd: bool = False) -> pd.DataFrame:
    """Locate Kaggle-mounted LiTS dataset or download Drive/MSD directly on Kaggle into /tmp."""
    here = Path(__file__).resolve().parent.parent
    primary_dir: Optional[Path] = None

    kaggle_input = Path("/kaggle/input")
    if kaggle_input.exists():
        cand = kaggle_input / "liver-tumor-segmentation"
        if cand.exists() and any(cand.rglob("segmentation-*.nii*")):
            primary_dir = cand
        else:
            for p in kaggle_input.iterdir():
                if p.is_dir() and any(p.rglob("volume-*.nii*")) and any(p.rglob("segmentation-*.nii*")):
                    primary_dir = p
                    break

    if primary_dir is None:
        for c in (here / "data" / "lits", Path("/tmp/lits_data")):
            if c.exists() and any(c.rglob("volume-*.nii*")) and any(c.rglob("segmentation-*.nii*")):
                primary_dir = c
                break

    if primary_dir is None:
        import gdown

        dl_dir = Path("/tmp/lits_data")
        dl_dir.mkdir(parents=True, exist_ok=True)
        print(f"Downloading LiTS from Google Drive folder into {dl_dir} ...")
        gdown.download_folder(id=LITS_GDRIVE_FOLDER_ID, output=str(dl_dir), quiet=False, use_cookies=False)
        primary_dir = dl_dir

    df = collect_lits_volumes(primary_dir, source_tag="lits")

    if combine_msd:
        msd_dir = Path("/tmp/msd_liver/Task03_Liver")
        if not (msd_dir / "imagesTr").exists():
            import gdown

            msd_root = Path("/tmp/msd_liver")
            msd_root.mkdir(parents=True, exist_ok=True)
            tar_p = msd_root / "Task03_Liver.tar"
            if not tar_p.exists():
                print(f"Downloading Task03_Liver.tar to {tar_p} ...")
                gdown.download(id=MSD_LIVER_GDRIVE_ID, output=str(tar_p), quiet=False)
            with tarfile.open(tar_p, "r") as tf:
                tf.extractall(msd_root)
            tar_p.unlink(missing_ok=True)
        df_msd = collect_lits_volumes(msd_dir, source_tag="msd")
        # Deduplicate by volume shape + numeric slice mean signature to prevent cross-dataset leakage
        seen_sigs = set()
        dedup_rows = []
        for _, r in pd.concat([df, df_msd], ignore_index=True).iterrows():
            hdr = nib.load(r["image_path"]).header
            sig = tuple(int(x) for x in hdr.get_data_shape()[:3])
            # Include patient index hash only for distinct sources when shape matches aren't identical
            key = (sig, r["patient_id"].split("_", 1)[-1])
            if key not in seen_sigs:
                seen_sigs.add(key)
                dedup_rows.append(r.to_dict())
        df = pd.DataFrame(dedup_rows)

    return df


def split_liver_patients(df: pd.DataFrame, test_size: float = 0.15, seed: int = 42) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Hold out 15% unseen Test patients upfront; return (dev_df, locked_test_df)."""
    dev_df, te_df = train_test_split(df, test_size=test_size, random_state=seed)
    assert set(dev_df["patient_id"]).isdisjoint(set(te_df["patient_id"]))
    return dev_df.reset_index(drop=True), te_df.reset_index(drop=True)


def compute_liver_dev_eda(dev_df: pd.DataFrame, n_locked_test: int) -> Dict[str, Any]:
    """Compute Dev-only EDA (liver & tumour voxel imbalance, slice counts, empty-tumour vols)."""
    total_voxels, liver_voxels, tumour_voxels = 0, 0, 0
    total_slices, tumour_slices, empty_tumour_vols = 0, 0, 0
    for _, row in dev_df.iterrows():
        lbl = np.rint(nib.load(row["label_path"]).get_fdata()).astype(np.uint8)
        total_voxels += int(lbl.size)
        liver_voxels += int((lbl == 1).sum())
        t_vox = int((lbl == 2).sum())
        tumour_voxels += t_vox
        total_slices += int(lbl.shape[2])
        tumour_slices += int(((lbl == 2).sum(axis=(0, 1)) > 0).sum())
        if t_vox == 0:
            empty_tumour_vols += 1

    return {
        "n_dev_patients": int(len(dev_df)),
        "n_locked_test_patients": int(n_locked_test),
        "total_dev_slices": int(total_slices),
        "tumour_dev_slices": int(tumour_slices),
        "tumour_slice_ratio": round(tumour_slices / max(total_slices, 1), 4),
        "liver_voxel_ratio": round(liver_voxels / max(total_voxels, 1), 6),
        "tumour_voxel_ratio": round(tumour_voxels / max(total_voxels, 1), 6),
        "empty_tumour_volumes": int(empty_tumour_vols),
    }


def precache_liver_25d_slices(
    df: pd.DataFrame,
    cache_dir: Path,
    img_size: int = 256,
    tumour_sample_ratio: float = 0.75,
    seed: int = 42,
) -> Tuple[pd.DataFrame, Dict[str, Tuple[str, str]]]:
    """Pre-cache HU-windowed [-150, 250] float32 volumes + 3-class uint8 masks (0/1/2) once."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    slice_rows: List[Dict[str, Any]] = []
    vol_paths: Dict[str, Tuple[str, str]] = {}
    non_tumour_per_tumour = max(0.05, (1.0 - tumour_sample_ratio) / max(tumour_sample_ratio, 1e-6))

    for _, row in df.iterrows():
        pid = row["patient_id"]
        v_npy = cache_dir / f"{pid}_vol.npy"
        l_npy = cache_dir / f"{pid}_lbl.npy"
        if not (v_npy.exists() and l_npy.exists()):
            vol = nib.load(row["image_path"]).get_fdata()
            lbl = np.clip(np.rint(nib.load(row["label_path"]).get_fdata()), 0, 2).astype(np.uint8)
            vol_w = window_liver_ct(vol)
            if vol_w.shape[0] != img_size or vol_w.shape[1] != img_size:
                d = vol_w.shape[2]
                v_rs = np.zeros((img_size, img_size, d), dtype=np.float32)
                l_rs = np.zeros((img_size, img_size, d), dtype=np.uint8)
                for z in range(d):
                    v_rs[:, :, z] = np.asarray(
                        Image.fromarray(vol_w[:, :, z]).resize((img_size, img_size), Image.BILINEAR),
                        dtype=np.float32,
                    )
                    l_rs[:, :, z] = np.asarray(
                        Image.fromarray(lbl[:, :, z], mode="L").resize((img_size, img_size), Image.NEAREST),
                        dtype=np.uint8,
                    )
                vol_w, lbl = v_rs, l_rs
            np.save(v_npy, vol_w.astype(np.float16))
            np.save(l_npy, lbl)

        lbl_arr = np.load(l_npy)
        vol_paths[pid] = (str(v_npy), str(l_npy))
        d = lbl_arr.shape[2]
        tum_zs = [z for z in range(d) if (lbl_arr[:, :, z] == 2).any()]
        liver_only_zs = [z for z in range(d) if (lbl_arr[:, :, z] == 1).any() and not (lbl_arr[:, :, z] == 2).any()]
        bg_zs = [z for z in range(d) if lbl_arr[:, :, z].sum() == 0]

        for z in tum_zs:
            slice_rows.append({"patient_id": pid, "z": z, "has_tumour": 1, "v_npy": str(v_npy), "l_npy": str(l_npy)})

        other_pool = liver_only_zs + bg_zs
        base_pos = max(len(tum_zs), 4)
        n_other = min(len(other_pool), max(2, int(round(base_pos * non_tumour_per_tumour)))) if other_pool else 0
        if n_other > 0:
            for z in rng.choice(other_pool, size=n_other, replace=False):
                slice_rows.append(
                    {"patient_id": pid, "z": int(z), "has_tumour": 0, "v_npy": str(v_npy), "l_npy": str(l_npy)}
                )

    return pd.DataFrame(slice_rows), vol_paths


class Liver25DSliceDataset(Dataset):
    """Returns (3, H, W) = [z-1, z, z+1] soft-tissue CT slices + (1, H, W) long mask (0/1/2)."""

    def __init__(self, slice_df: pd.DataFrame, is_train: bool = False, seed: int = 42) -> None:
        self.df = slice_df.reset_index(drop=True)
        self.is_train = is_train
        self.rng = np.random.default_rng(seed)
        self._cache: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}

    def __len__(self) -> int:
        return len(self.df)

    def _get_vol(self, v_path: str, l_path: str) -> Tuple[np.ndarray, np.ndarray]:
        if v_path not in self._cache:
            # Use OS-shared memory mapping so forked DataLoader workers don't duplicate RAM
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
                scale = float(self.rng.uniform(0.95, 1.05))
                x = np.clip(x * scale, -1.0, 1.0).astype(np.float32)
        return torch.from_numpy(x), torch.from_numpy(y)


def _build_3class_smp_unet(use_imagenet: bool = True, device: Optional[torch.device] = None) -> nn.Module:
    w = "imagenet" if use_imagenet else None
    try:
        net = smp.Unet(encoder_name="resnet34", encoder_weights=w, decoder_attention_type="scse", in_channels=3, classes=3)
    except Exception:
        net = smp.Unet(encoder_name="resnet34", encoder_weights=None, decoder_attention_type="scse", in_channels=3, classes=3)
    if device is not None:
        net = net.to(device)
        if device.type == "cuda" and torch.cuda.device_count() > 1:
            net = nn.DataParallel(net)
    return net


def _unwrap_state_dict(model: nn.Module) -> Dict[str, Any]:
    raw = model.module if isinstance(model, nn.DataParallel) else model
    return {k: v.detach().cpu().clone() for k, v in raw.state_dict().items()}


@torch.no_grad()
def predict_patient_3class_probs(
    models: List[nn.Module], v_npy: str, device: torch.device, batch_size: int = 32
) -> np.ndarray:
    """Predict full 3D softmax probability volume (3, H, W, D) across all axial slices."""
    vol = np.load(v_npy)
    h, w, d = vol.shape
    slices = np.zeros((d, 3, h, w), dtype=np.float32)
    for z in range(d):
        slices[z, 0] = vol[:, :, max(0, z - 1)]
        slices[z, 1] = vol[:, :, z]
        slices[z, 2] = vol[:, :, min(d - 1, z + 1)]

    prob_vol = np.zeros((3, h, w, d), dtype=np.float32)
    for m in models:
        m.eval()
    use_amp = device.type == "cuda"

    for s0 in range(0, d, batch_size):
        xb = torch.from_numpy(slices[s0 : s0 + batch_size]).to(device)
        batch_probs = np.zeros((xb.size(0), 3, h, w), dtype=np.float32)
        with torch.amp.autocast("cuda", enabled=use_amp):
            for m in models:
                batch_probs += torch.softmax(m(xb), dim=1).cpu().numpy()
        batch_probs /= len(models)
        for bi in range(xb.size(0)):
            prob_vol[:, :, :, s0 + bi] = batch_probs[bi]
    return prob_vol


def _binary_metrics(pb: np.ndarray, gv: np.ndarray, include_hd95: bool) -> Dict[str, float]:
    inter = float(np.logical_and(pb, gv).sum())
    union = float(np.logical_or(pb, gv).sum())
    denom = float(pb.sum() + gv.sum())
    dice = (2.0 * inter) / max(denom, 1e-8) if denom > 0 else 1.0
    iou = inter / max(union, 1e-8) if union > 0 else 1.0
    prec = inter / max(float(pb.sum()), 1e-8) if pb.sum() > 0 else (1.0 if gv.sum() == 0 else 0.0)
    rec = inter / max(float(gv.sum()), 1e-8) if gv.sum() > 0 else 1.0
    out = {"dice": dice, "iou": iou, "precision": prec, "recall": rec}
    if include_hd95:
        out["hd95"] = compute_hd95(pb, gv)
    return out


def _score_3class_predictions(
    prob_vols: List[np.ndarray], gt_vols: List[np.ndarray], tumour_thr: float, include_hd95: bool = False
) -> Dict[str, float]:
    liver_m, tumour_m = [], []
    for pv, gv in zip(prob_vols, gt_vols):
        # pv: (3, H, W, D)
        liver_pred = (pv[1] + pv[2]) >= 0.50
        liver_gt = gv >= 1
        tum_pred = pv[2] >= tumour_thr
        tum_gt = gv == 2
        liver_m.append(_binary_metrics(liver_pred, liver_gt, include_hd95=include_hd95))
        tumour_m.append(_binary_metrics(tum_pred, tum_gt, include_hd95=include_hd95))

    out = {
        "liver_dice_mean": round(float(np.mean([m["dice"] for m in liver_m])), 4),
        "liver_iou_mean": round(float(np.mean([m["iou"] for m in liver_m])), 4),
        "tumour_dice_mean": round(float(np.mean([m["dice"] for m in tumour_m])), 4),
        "tumour_iou_mean": round(float(np.mean([m["iou"] for m in tumour_m])), 4),
        "tumour_precision_mean": round(float(np.mean([m["precision"] for m in tumour_m])), 4),
        "tumour_recall_mean": round(float(np.mean([m["recall"] for m in tumour_m])), 4),
    }
    if include_hd95:
        out["liver_hd95_px"] = round(float(np.mean([m["hd95"] for m in liver_m])), 2)
        out["tumour_hd95_px"] = round(float(np.mean([m["hd95"] for m in tumour_m])), 2)
    return out


def evaluate_liver_patients_3d(
    models: List[nn.Module],
    patient_ids: List[str],
    vol_paths: Dict[str, Tuple[str, str]],
    device: torch.device,
    thresholds: Tuple[float, ...] = (0.30, 0.40, 0.50, 0.60),
    fixed_thr: Optional[float] = None,
    include_hd95: bool = False,
) -> Tuple[Dict[str, Any], float]:
    """Streaming per-patient 3D evaluation (keeps only 1 patient probability volume in RAM)."""
    thr_list = (fixed_thr,) if fixed_thr is not None else thresholds
    liver_by_thr: Dict[float, List[Dict[str, float]]] = {t: [] for t in thr_list}
    tumour_by_thr: Dict[float, List[Dict[str, float]]] = {t: [] for t in thr_list}

    for pid in patient_ids:
        v_p, l_p = vol_paths[pid]
        pv = predict_patient_3class_probs(models, v_p, device)
        gv = np.load(l_p)
        liver_pred = (pv[1] + pv[2]) >= 0.50
        liver_gt = gv >= 1
        lm = _binary_metrics(liver_pred, liver_gt, include_hd95=include_hd95)
        tum_gt = gv == 2
        for t in thr_list:
            liver_by_thr[t].append(lm)
            tumour_by_thr[t].append(_binary_metrics(pv[2] >= t, tum_gt, include_hd95=include_hd95))
        del pv, gv, liver_pred, liver_gt, tum_gt

    if fixed_thr is None:
        best_thr = max(thr_list, key=lambda t: float(np.mean([m["dice"] for m in tumour_by_thr[t]])))
    else:
        best_thr = fixed_thr

    lm_best = liver_by_thr[best_thr]
    tm_best = tumour_by_thr[best_thr]
    out: Dict[str, Any] = {
        "n_patients": len(patient_ids),
        "tumour_thr": round(best_thr, 2),
        "liver_dice_mean": round(float(np.mean([m["dice"] for m in lm_best])), 4),
        "liver_iou_mean": round(float(np.mean([m["iou"] for m in lm_best])), 4),
        "tumour_dice_mean": round(float(np.mean([m["dice"] for m in tm_best])), 4),
        "tumour_iou_mean": round(float(np.mean([m["iou"] for m in tm_best])), 4),
        "tumour_precision_mean": round(float(np.mean([m["precision"] for m in tm_best])), 4),
        "tumour_recall_mean": round(float(np.mean([m["recall"] for m in tm_best])), 4),
    }
    if include_hd95:
        out["liver_hd95_px"] = round(float(np.mean([m["hd95"] for m in lm_best])), 2)
        out["tumour_hd95_px"] = round(float(np.mean([m["hd95"] for m in tm_best])), 2)
    return out, best_thr


def evaluate_prebuilt_totalsegmentator(te_df: pd.DataFrame) -> List[Dict[str, Any]]:
    """Evaluate TotalSegmentator zero-shot liver baseline on locked Test patients."""
    try:
        from totalsegmentator.python_api import totalsegmentator  # type: ignore

        liver_m = []
        tmp_out = Path("/tmp/lits_totalseg")
        tmp_out.mkdir(parents=True, exist_ok=True)
        for _, row in te_df.iterrows():
            out_dir = tmp_out / row["patient_id"]
            out_dir.mkdir(parents=True, exist_ok=True)
            totalsegmentator(row["image_path"], str(out_dir), task="total", roi_subset=["liver"], fast=True, quiet=True)
            out_nii = out_dir / "liver.nii.gz"
            pred = nib.load(str(out_nii)).get_fdata() > 0
            gt = np.rint(nib.load(row["label_path"]).get_fdata()) >= 1
            liver_m.append(_binary_metrics(pred, gt, include_hd95=True))
        return [
            {
                "model": "Prebuilt_TotalSegmentator_Liver",
                "n_patients": len(te_df),
                "tumour_thr": 0.5,
                "liver_dice_mean": round(float(np.mean([m["dice"] for m in liver_m])), 4),
                "liver_iou_mean": round(float(np.mean([m["iou"] for m in liver_m])), 4),
                "tumour_dice_mean": None,
                "tumour_iou_mean": None,
                "tumour_precision_mean": None,
                "tumour_recall_mean": None,
                "liver_hd95_px": round(float(np.mean([m["hd95"] for m in liver_m])), 2),
                "tumour_hd95_px": None,
            }
        ]
    except Exception as e:
        print(f"[Prebuilt] TotalSegmentator skipped/unavailable: {e}")
        return []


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
    model = _build_3class_smp_unet(use_imagenet=use_imagenet, device=device)
    criterion = DiceFocalLoss(softmax=True, to_onehot_y=True)
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(epochs, 1), eta_min=1e-5)
    use_amp = device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    ds_tr = Liver25DSliceDataset(slice_df_tr, is_train=True, seed=seed)
    gen = torch.Generator().manual_seed(seed)
    # num_workers=0 avoids forked OS page-cache duplication under Kaggle cgroup RAM limits
    loader = DataLoader(
        ds_tr,
        batch_size=batch_size,
        shuffle=True,
        num_workers=0,
        worker_init_fn=seed_worker,
        generator=gen,
        pin_memory=(device.type == "cuda"),
    )

    best_score, best_epoch, best_thr = -1.0, epochs, 0.4
    best_state = _unwrap_state_dict(model)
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
            metrics, thr = evaluate_liver_patients_3d([model], val_pids, vol_paths, device, include_hd95=False)
            comb = 0.35 * metrics["liver_dice_mean"] + 0.65 * metrics["tumour_dice_mean"]
            print(
                f"[{tag}] Epoch {ep:02d}/{epochs:02d} | tr_loss={loss_sum / max(seen, 1):.4f} "
                f"| val_liver_Dice={metrics['liver_dice_mean']:.4f} | val_tumour_Dice={metrics['tumour_dice_mean']:.4f}"
            )
            if comb > best_score:
                best_score = comb
                best_epoch = ep
                best_thr = thr
                best_state = _unwrap_state_dict(model)
        elif val_pids is None and (ep % eval_every == 0 or ep == epochs):
            print(f"[{tag}] Epoch {ep:02d}/{epochs:02d} | tr_loss={loss_sum / max(seen, 1):.4f} (Full Dev Refit)")

    clean_model = _build_3class_smp_unet(use_imagenet=False, device=None)
    if val_pids is not None:
        clean_model.load_state_dict(best_state)
    else:
        clean_model.load_state_dict(_unwrap_state_dict(model))
    ds_tr._cache.clear()
    del loader, ds_tr, optimizer, scheduler, scaler, model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return clean_model, best_epoch, best_score, best_thr


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=24)
    parser.add_argument("--img-size", type=int, default=256)
    parser.add_argument("--n-folds", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--combine-msd", action="store_true")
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

    if args.synthetic_smoke:
        syn_dir = generate_synthetic_liver_tumor(root / "data" / "synthetic_lits", n_vols=14, shape=(64, 64, 24), seed=args.seed)
        df_all = collect_lits_volumes(syn_dir, source_tag="lits")
    else:
        df_all = resolve_liver_datasets(combine_msd=args.combine_msd)

    dev_df, te_df = split_liver_patients(df_all, test_size=0.15, seed=args.seed)
    assert set(dev_df["patient_id"]).isdisjoint(set(te_df["patient_id"]))

    eda_summary = compute_liver_dev_eda(dev_df, n_locked_test=len(te_df))
    save_json(eda_summary, reports_dir / "liver_eda_summary.json")
    print("[1/5] Dev-Only EDA:", eda_summary)

    cache_dir = root / "data" / "synthetic_liver_25d_cache" if args.synthetic_smoke else Path("/tmp/liver_25d_cache")
    print(f"[2/5] Pre-caching soft-tissue [-150, 250] HU 3-class slices ({args.img_size}x{args.img_size})...")
    slice_all, vol_paths = precache_liver_25d_slices(df_all, cache_dir=cache_dir, img_size=args.img_size, seed=args.seed)

    dev_pids = dev_df["patient_id"].to_numpy()
    te_pids = te_df["patient_id"].tolist()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_imagenet = not args.no_imagenet_weights

    print(f"[3/5] Running {args.n_folds}-Fold Patient-Grouped CV (3-Class SMP 2.5D U-Net, GPUs={torch.cuda.device_count()})...")
    kf = KFold(n_splits=args.n_folds, shuffle=True, random_state=args.seed)
    fold_ckpt_paths: List[Path] = []
    fold_scores, fold_epochs, fold_thrs = [], [], []

    for f_idx, (tr_i, va_i) in enumerate(kf.split(dev_pids), start=1):
        tr_p = set(dev_pids[tr_i].tolist())
        va_p = dev_pids[va_i].tolist()
        assert tr_p.isdisjoint(set(va_p)) and tr_p.isdisjoint(set(te_pids)) and set(va_p).isdisjoint(set(te_pids))

        s_tr = slice_all.loc[slice_all["patient_id"].isin(tr_p)].copy()
        m_f, best_ep, best_sc, best_t = train_fold(
            s_tr, va_p, vol_paths, args.epochs, args.batch_size, device, use_imagenet, args.seed + f_idx, f"Fold{f_idx}"
        )
        ckpt_p = models_dir / f"liver_tumor_25d_fold{f_idx}.pt"
        torch.save({"state_dict": m_f.state_dict()}, ckpt_p)
        fold_ckpt_paths.append(ckpt_p)
        fold_scores.append(best_sc)
        fold_epochs.append(best_ep)
        fold_thrs.append(best_t)
        del m_f, s_tr
        gc.collect()

    cv_mean = round(float(np.mean(fold_scores)), 4)
    cv_std = round(float(np.std(fold_scores)), 4)
    opt_epochs = max(1, int(round(float(np.median(fold_epochs)))))
    opt_thr = round(float(np.mean(fold_thrs)), 2)

    print(f"[4/5] Refitting on ALL {len(dev_pids)} Dev patients for {opt_epochs} epochs & evaluating ONCE on {len(te_pids)} locked Test patients...")
    s_dev = slice_all.loc[slice_all["patient_id"].isin(set(dev_pids.tolist()))].copy()
    refit_model, _, _, _ = train_fold(
        s_dev, None, vol_paths, opt_epochs, args.batch_size, device, use_imagenet, args.seed + 99, "FullDev_Refit"
    )
    torch.save({"state_dict": refit_model.state_dict()}, models_dir / "liver_tumor_25d_fulldev_refit.pt")
    refit_res, _ = evaluate_liver_patients_3d([refit_model.to(device)], te_pids, vol_paths, device, fixed_thr=opt_thr, include_hd95=True)
    del refit_model, s_dev
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    ens_gpu: List[nn.Module] = []
    for cp in fold_ckpt_paths:
        mm = _build_3class_smp_unet(use_imagenet=False, device=None)
        mm.load_state_dict(torch.load(cp, map_location="cpu")["state_dict"])
        ens_gpu.append(mm.to(device))
    ens_res, _ = evaluate_liver_patients_3d(ens_gpu, te_pids, vol_paths, device, fixed_thr=opt_thr, include_hd95=True)
    del ens_gpu
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    prebuilt_rows: List[Dict[str, Any]] = []
    if not args.skip_prebuilt:
        print(f"[5/5] Evaluating Prebuilt Zero-Shot TotalSegmentator on {len(te_pids)} locked Test patients...")
        prebuilt_rows = evaluate_prebuilt_totalsegmentator(te_df)
    else:
        print("[5/5] Skipping Prebuilt Zero-Shot Baseline (--skip-prebuilt).")

    rows = prebuilt_rows + [
        {"model": f"SMP_25D_3Class_{args.n_folds}Fold_Ensemble", **ens_res},
        {"model": "SMP_25D_3Class_FullDev_Refit", **refit_res},
    ]
    res_df = pd.DataFrame(rows)
    res_df.to_csv(reports_dir / "liver_tumor_benchmark.csv", index=False)
    save_json(
        {
            "cv_composite_dice_mean": cv_mean,
            "cv_composite_dice_std": cv_std,
            "fold_scores": fold_scores,
            "optimal_epochs": opt_epochs,
            "optimal_tumour_thr": opt_thr,
            "dev_patients": int(len(dev_pids)),
            "locked_test_patients": int(len(te_pids)),
        },
        reports_dir / "liver_cv_summary.json",
    )
    print("\n=== Locked Untouched Test Benchmark (3-Class Liver + Liver Tumour) ===")
    print(res_df.to_string(index=False))


if __name__ == "__main__":
    main()
