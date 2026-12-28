"""Stage 4 v5: High-Resolution Liver-ROI Cascade Tumour Segmentation (Full 131 LiTS Volumes).

Key upgrades over v4 (0.43 Tumour Dice -> targets substantial gain, keeping Liver 0.95+):
1. Combines BOTH `andrewmvd/liver-tumor-segmentation` + `andrewmvd/liver-tumor-segmentation-part-2`
   (all 131 labeled LiTS 3D CT volumes instead of only 51 — ~2.6x more data, 0 bytes locally).
2. Tight Liver-ROI cropping (+16px margin) resized to 384x384 -> ~4x-6x more pixels per tumour!
3. Multi-Window 3-Channel Liver Contrast Input:
   - ch0: Liver HU window [0, 150] HU (sharp hypodense tumour-vs-parenchyma contrast)
   - ch1: Soft-tissue HU window [-100, 200] HU (organ boundary & vessel context)
   - ch2: Adjacent-slice avg liver window 0.5*(z-1 + z+1) (3D continuity vs 2D vessels)
4. Stronger decoder: SMP U-Net++ (ResNet34 + scSE) + DiceFocalLoss + 3D connected-component cleanup.
5. Zero-hang execution: 3-Fold Patient-Grouped CV on ~111 Dev patients, disk-backed checkpoints,
   direct 3-Fold Ensemble evaluation on ~20 Locked Test patients (no stalled 6th refit run).
"""

from __future__ import annotations

import argparse
import gc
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
from monai.losses import DiceFocalLoss
from PIL import Image
from scipy.ndimage import label as cc_label
from sklearn.model_selection import KFold, train_test_split
from torch.utils.data import DataLoader, Dataset

from dataset_cxr import save_json, seed_everything, seed_worker
from metrics_seg import compute_hd95


def window_hu(arr: np.ndarray, hu_min: float, hu_max: float) -> np.ndarray:
    """Clip HU range and scale linearly to [-1.0, 1.0]."""
    clipped = np.clip(arr.astype(np.float32), hu_min, hu_max)
    return (((clipped - hu_min) / (hu_max - hu_min)) * 2.0 - 1.0).astype(np.float32)


def generate_synthetic_lits_v5(
    out_dir: Path, n_vols: int = 12, shape: Tuple[int, int, int] = (96, 96, 20), seed: int = 42
) -> Path:
    rng = np.random.default_rng(seed)
    vdir = out_dir / "volume_pt1"
    sdir = out_dir / "segmentations"
    vdir.mkdir(parents=True, exist_ok=True)
    sdir.mkdir(parents=True, exist_ok=True)
    h, w, d = shape
    yy, xx, zz = np.ogrid[:h, :w, :d]
    affine = np.eye(4, dtype=np.float32)

    for i in range(n_vols):
        vol = rng.normal(-80.0, 20.0, size=shape).astype(np.float32)
        cx, cy, cz = w // 2, h // 2, d // 2
        liver = (((xx - cx) / 22.0) ** 2 + ((yy - cy) / 20.0) ** 2 + ((zz - cz) / 7.0) ** 2) <= 1.0
        tx, ty = cx + int(rng.integers(-6, 7)), cy + int(rng.integers(-6, 7))
        tumour = (((xx - tx) / 6.0) ** 2 + ((yy - ty) / 6.0) ** 2 + ((zz - cz) / 3.0) ** 2) <= 1.0
        tumour = np.logical_and(tumour, liver)
        vol[liver] = rng.normal(75.0, 8.0, size=int(liver.sum())).astype(np.float32)
        vol[tumour] = rng.normal(35.0, 7.0, size=int(tumour.sum())).astype(np.float32)
        lbl = np.zeros(shape, dtype=np.uint8)
        lbl[liver] = 1
        lbl[tumour] = 2
        nib.save(nib.Nifti1Image(vol, affine), str(vdir / f"volume-{i}.nii"))
        nib.save(nib.Nifti1Image(lbl, affine), str(sdir / f"segmentation-{i}.nii"))
    return out_dir


def collect_all_lits_volumes(roots: List[Path]) -> pd.DataFrame:
    """Scan one or more LiTS directories (part-1 + part-2) and pair ALL unique volume-<id> / segmentation-<id>."""
    vol_map: Dict[str, Path] = {}
    seg_map: Dict[str, Path] = {}
    for root in roots:
        if not root.exists():
            continue
        for p in sorted(root.rglob("*.nii*")):
            if p.name.startswith("._"):
                continue
            stem = p.name.replace(".nii.gz", "").replace(".nii", "")
            if stem.startswith("volume-"):
                vol_map.setdefault(stem.split("volume-", 1)[1], p)
            elif stem.startswith("segmentation-"):
                seg_map.setdefault(stem.split("segmentation-", 1)[1], p)

    rows = []
    for vid in sorted(vol_map.keys(), key=lambda x: (len(x), x)):
        if vid in seg_map:
            rows.append({"patient_id": f"lits_{vid}", "image_path": str(vol_map[vid]), "label_path": str(seg_map[vid])})
    print(f"Scanned {len(roots)} root(s) -> found {len(vol_map)} volume(s), {len(seg_map)} mask(s), {len(rows)} paired.")
    return pd.DataFrame(rows)


def resolve_lits_roots() -> List[Path]:
    kaggle_input = Path("/kaggle/input")
    if kaggle_input.exists():
        entries = sorted([str(p) for p in kaggle_input.iterdir()])
        print("Kaggle /kaggle/input top-level entries:", entries)
        # Scan /kaggle/input recursively so both /kaggle/input/<slug>/ and /kaggle/input/datasets/<owner>/<slug>/ match
        return [kaggle_input]
    local = Path(__file__).resolve().parent.parent / "data" / "lits"
    if local.exists():
        return [local]
    raise FileNotFoundError("No LiTS liver datasets found in /kaggle/input/ or local data/lits.")


def compute_liver_bbox(lbl_3d: np.ndarray, margin: int = 16) -> Optional[Tuple[int, int, int, int]]:
    """Compute tight 2D XY bounding box (y0, y1, x0, x1) enclosing the liver mask (lbl >= 1)."""
    mask_xy = (lbl_3d >= 1).any(axis=2)
    ys, xs = np.where(mask_xy)
    if len(ys) == 0:
        return None
    h, w = lbl_3d.shape[:2]
    y0 = max(0, int(ys.min()) - margin)
    y1 = min(h, int(ys.max()) + margin + 1)
    x0 = max(0, int(xs.min()) - margin)
    x1 = min(w, int(xs.max()) + margin + 1)
    return (y0, y1, x0, x1)


def precache_liver_roi_volumes(
    df: pd.DataFrame,
    cache_dir: Path,
    img_size: int = 384,
    margin: int = 16,
    neg_to_pos_ratio: float = 0.65,
    seed: int = 42,
) -> Tuple[pd.DataFrame, Dict[str, Tuple[str, str]], Dict[str, Any]]:
    """Crop every volume to its tight Liver ROI and cache 2-window float16 arrays + binary tumour masks."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    slice_rows: List[Dict[str, Any]] = []
    vol_paths: Dict[str, Tuple[str, str]] = {}

    total_tum_vox, total_liv_vox, empty_tum_vols, total_tum_slices, total_liv_slices = 0, 0, 0, 0, 0

    for _, row in df.iterrows():
        pid = row["patient_id"]
        v_npy = cache_dir / f"{pid}_roi_vol.npy"  # shape (2, img_size, img_size, D_liver) float16
        l_npy = cache_dir / f"{pid}_roi_tum.npy"  # shape (img_size, img_size, D_liver) uint8

        if not (v_npy.exists() and l_npy.exists()):
            lbl_raw = np.clip(np.rint(nib.load(row["label_path"]).get_fdata()), 0, 2).astype(np.uint8)
            bbox = compute_liver_bbox(lbl_raw, margin=margin)
            if bbox is None:
                continue
            y0, y1, x0, x1 = bbox
            zs = np.where((lbl_raw >= 1).any(axis=(0, 1)))[0]
            z0 = max(0, int(zs.min()) - 2)
            z1 = min(lbl_raw.shape[2], int(zs.max()) + 3)

            vol_raw = nib.load(row["image_path"]).get_fdata()[y0:y1, x0:x1, z0:z1]
            lbl_crop = lbl_raw[y0:y1, x0:x1, z0:z1]
            tum_crop = (lbl_crop == 2).astype(np.uint8)

            total_liv_vox += int((lbl_crop >= 1).sum())
            tv = int(tum_crop.sum())
            total_tum_vox += tv
            if tv == 0:
                empty_tum_vols += 1

            ch_liv = window_hu(vol_raw, 0.0, 150.0)
            ch_soft = window_hu(vol_raw, -100.0, 200.0)
            d_crop = vol_raw.shape[2]

            v_out = np.zeros((2, img_size, img_size, d_crop), dtype=np.float16)
            l_out = np.zeros((img_size, img_size, d_crop), dtype=np.uint8)
            for z in range(d_crop):
                v_out[0, :, :, z] = np.asarray(
                    Image.fromarray(ch_liv[:, :, z]).resize((img_size, img_size), Image.BILINEAR), dtype=np.float16
                )
                v_out[1, :, :, z] = np.asarray(
                    Image.fromarray(ch_soft[:, :, z]).resize((img_size, img_size), Image.BILINEAR), dtype=np.float16
                )
                l_out[:, :, z] = (
                    np.asarray(Image.fromarray(tum_crop[:, :, z] * 255).resize((img_size, img_size), Image.NEAREST), dtype=np.uint8)
                    > 127
                ).astype(np.uint8)

            np.save(v_npy, v_out)
            np.save(l_npy, l_out)
            del vol_raw, lbl_raw, lbl_crop, tum_crop, ch_liv, ch_soft, v_out

        if not l_npy.exists():
            continue
        tum_arr = np.load(l_npy)
        vol_paths[pid] = (str(v_npy), str(l_npy))
        d_crop = tum_arr.shape[2]
        total_liv_slices += d_crop
        pos_zs = [z for z in range(d_crop) if tum_arr[:, :, z].any()]
        neg_zs = [z for z in range(d_crop) if not tum_arr[:, :, z].any()]
        total_tum_slices += len(pos_zs)

        for z in pos_zs:
            slice_rows.append({"patient_id": pid, "z": z, "has_tumour": 1, "v_npy": str(v_npy), "l_npy": str(l_npy)})
        n_neg = min(len(neg_zs), max(4, int(round(max(len(pos_zs), 4) * neg_to_pos_ratio)))) if neg_zs else 0
        if n_neg > 0:
            for z in rng.choice(neg_zs, size=n_neg, replace=False):
                slice_rows.append({"patient_id": pid, "z": int(z), "has_tumour": 0, "v_npy": str(v_npy), "l_npy": str(l_npy)})

    eda = {
        "n_cached_patients": int(len(vol_paths)),
        "total_liver_roi_slices": int(total_liv_slices),
        "total_tumour_slices": int(total_tum_slices),
        "tumour_vs_liver_voxel_ratio": round(total_tum_vox / max(total_liv_vox, 1), 6),
        "empty_tumour_volumes": int(empty_tum_vols),
    }
    return pd.DataFrame(slice_rows), vol_paths, eda


class LiverTumourROISliceDataset(Dataset):
    """Returns (3, H, W) = [liver_win(z), soft_win(z), avg_liver_win(z-1, z+1)] + (1, H, W) tumour mask."""

    def __init__(self, slice_df: pd.DataFrame, is_train: bool = False, seed: int = 42) -> None:
        self.df = slice_df.reset_index(drop=True)
        self.is_train = is_train
        self.rng = np.random.default_rng(seed)
        self._cache: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}

    def __len__(self) -> int:
        return len(self.df)

    def _get(self, v_path: str, l_path: str) -> Tuple[np.ndarray, np.ndarray]:
        if v_path not in self._cache:
            # Cap open mmap handles + page-cache pressure to max 8 volumes
            if len(self._cache) >= 8:
                oldest = next(iter(self._cache))
                del self._cache[oldest]
            self._cache[v_path] = (np.load(v_path, mmap_mode="r"), np.load(l_path, mmap_mode="r"))
        return self._cache[v_path]

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        row = self.df.iloc[idx]
        vol, lbl = self._get(row["v_npy"], row["l_npy"])
        z = int(row["z"])
        d = vol.shape[3]
        z0, z2 = max(0, z - 1), min(d - 1, z + 1)
        ch0 = vol[0, :, :, z].astype(np.float32)
        ch1 = vol[1, :, :, z].astype(np.float32)
        ch2 = 0.5 * (vol[0, :, :, z0].astype(np.float32) + vol[0, :, :, z2].astype(np.float32))
        x = np.stack([ch0, ch1, ch2], axis=0)
        y = lbl[:, :, z][None, ...].astype(np.float32)

        if self.is_train:
            if self.rng.random() < 0.5:
                x = np.ascontiguousarray(x[:, :, ::-1])
                y = np.ascontiguousarray(y[:, :, ::-1])
            if self.rng.random() < 0.5:
                x = np.ascontiguousarray(x[:, ::-1, :])
                y = np.ascontiguousarray(y[:, ::-1, :])
            if self.rng.random() < 0.5:
                x = np.clip(x * float(self.rng.uniform(0.92, 1.08)), -1.0, 1.0).astype(np.float32)
        return torch.from_numpy(x), torch.from_numpy(y)


def _build_model(use_imagenet: bool = True, device: Optional[torch.device] = None) -> nn.Module:
    w = "imagenet" if use_imagenet else None
    try:
        net = smp.UnetPlusPlus(
            encoder_name="resnet34", encoder_weights=w, decoder_attention_type="scse", in_channels=3, classes=1
        )
    except Exception:
        net = smp.UnetPlusPlus(
            encoder_name="resnet34", encoder_weights=None, decoder_attention_type="scse", in_channels=3, classes=1
        )
    if device is not None:
        net = net.to(device)
        if device.type == "cuda" and torch.cuda.device_count() > 1:
            net = nn.DataParallel(net)
    return net


def _unwrap_sd(model: nn.Module) -> Dict[str, Any]:
    raw = model.module if isinstance(model, nn.DataParallel) else model
    return {k: v.detach().cpu().clone() for k, v in raw.state_dict().items()}


def remove_tiny_components_3d(mask: np.ndarray, min_voxels: int = 25) -> np.ndarray:
    """Drop tiny spurious 3D specks smaller than min_voxels."""
    if not mask.any():
        return mask
    labeled, n = cc_label(mask)
    if n == 0:
        return mask
    counts = np.bincount(labeled.ravel())
    keep = counts >= min_voxels
    keep[0] = False
    return keep[labeled]


@torch.no_grad()
def predict_roi_3d_probs(models: List[nn.Module], v_npy: str, device: torch.device, batch_size: int = 16) -> np.ndarray:
    """Stream 2.5D slice batches directly from mmap so peak validation RAM stays < 50 MB."""
    vol = np.load(v_npy, mmap_mode="r")  # (2, H, W, D)
    _, h, w, d = vol.shape
    prob_vol = np.zeros((h, w, d), dtype=np.float16)
    for m in models:
        m.eval()
    use_amp = device.type == "cuda"
    for s0 in range(0, d, batch_size):
        s1 = min(d, s0 + batch_size)
        chunk = np.zeros((s1 - s0, 3, h, w), dtype=np.float32)
        for bi, z in enumerate(range(s0, s1)):
            z0, z2 = max(0, z - 1), min(d - 1, z + 1)
            chunk[bi, 0] = vol[0, :, :, z]
            chunk[bi, 1] = vol[1, :, :, z]
            chunk[bi, 2] = 0.5 * (vol[0, :, :, z0].astype(np.float32) + vol[0, :, :, z2].astype(np.float32))
        xb = torch.from_numpy(chunk).to(device)
        bp = np.zeros((xb.size(0), h, w), dtype=np.float32)
        with torch.amp.autocast("cuda", enabled=use_amp):
            for m in models:
                bp += torch.sigmoid(m(xb))[:, 0].cpu().numpy()
        bp /= len(models)
        for bi in range(xb.size(0)):
            prob_vol[:, :, s0 + bi] = bp[bi].astype(np.float16)
        del chunk, xb, bp
    return prob_vol


def evaluate_tumour_3d(
    models: List[nn.Module],
    patient_ids: List[str],
    vol_paths: Dict[str, Tuple[str, str]],
    device: torch.device,
    thresholds: Tuple[float, ...] = (0.30, 0.40, 0.50, 0.60),
    fixed_thr: Optional[float] = None,
    min_cc_voxels: int = 25,
    include_hd95: bool = False,
) -> Tuple[Dict[str, Any], float]:
    thr_list = (fixed_thr,) if fixed_thr is not None else thresholds
    per_thr: Dict[float, List[Dict[str, float]]] = {t: [] for t in thr_list}
    global_inter: Dict[float, float] = {t: 0.0 for t in thr_list}
    global_denom: Dict[float, float] = {t: 0.0 for t in thr_list}

    for pid in patient_ids:
        v_p, l_p = vol_paths[pid]
        pv = predict_roi_3d_probs(models, v_p, device)
        gv = np.load(l_p) > 0
        for t in thr_list:
            pb = pv >= t
            if min_cc_voxels > 0:
                pb = remove_tiny_components_3d(pb, min_voxels=min_cc_voxels)
            inter = float(np.logical_and(pb, gv).sum())
            union = float(np.logical_or(pb, gv).sum())
            denom = float(pb.sum() + gv.sum())
            global_inter[t] += inter
            global_denom[t] += denom
            rec = {
                "dice": (2.0 * inter) / max(denom, 1e-8) if denom > 0 else 1.0,
                "iou": inter / max(union, 1e-8) if union > 0 else 1.0,
                "precision": inter / max(float(pb.sum()), 1e-8) if pb.sum() > 0 else (1.0 if gv.sum() == 0 else 0.0),
                "recall": inter / max(float(gv.sum()), 1e-8) if gv.sum() > 0 else 1.0,
            }
            if include_hd95:
                rec["hd95"] = compute_hd95(pb, gv)
            per_thr[t].append(rec)
        del pv, gv

    best_thr = fixed_thr if fixed_thr is not None else max(thr_list, key=lambda t: (2.0 * global_inter[t]) / max(global_denom[t], 1e-8))
    ms = per_thr[best_thr]
    dices = [m["dice"] for m in ms]
    out: Dict[str, Any] = {
        "n_patients": len(patient_ids),
        "threshold": round(best_thr, 2),
        "global_tumour_dice": round((2.0 * global_inter[best_thr]) / max(global_denom[best_thr], 1e-8), 4),
        "patient_dice_mean": round(float(np.mean(dices)), 4),
        "patient_dice_median": round(float(np.median(dices)), 4),
        "iou_mean": round(float(np.mean([m["iou"] for m in ms])), 4),
        "precision_mean": round(float(np.mean([m["precision"] for m in ms])), 4),
        "recall_mean": round(float(np.mean([m["recall"] for m in ms])), 4),
    }
    if include_hd95:
        out["hd95_px_mean"] = round(float(np.mean([m["hd95"] for m in ms])), 2)
    return out, best_thr


def train_fold(
    slice_df_tr: pd.DataFrame,
    val_pids: List[str],
    vol_paths: Dict[str, Tuple[str, str]],
    epochs: int,
    batch_size: int,
    device: torch.device,
    use_imagenet: bool,
    seed: int,
    tag: str,
) -> Tuple[nn.Module, float, float]:
    model = _build_model(use_imagenet=use_imagenet, device=device)
    criterion = DiceFocalLoss(sigmoid=True, gamma=2.0)
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(epochs, 1), eta_min=1e-5)
    use_amp = device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    ds_tr = LiverTumourROISliceDataset(slice_df_tr, is_train=True, seed=seed)
    gen = torch.Generator().manual_seed(seed)
    loader = DataLoader(ds_tr, batch_size=batch_size, shuffle=True, num_workers=0, worker_init_fn=seed_worker, generator=gen, pin_memory=(device.type == "cuda"))

    best_score, best_thr = -1.0, 0.4
    best_state = _unwrap_sd(model)
    eval_every = max(1, epochs // 6)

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

        if ep % eval_every == 0 or ep == epochs:
            m, thr = evaluate_tumour_3d([model], val_pids, vol_paths, device, include_hd95=False)
            sc = 0.5 * m["global_tumour_dice"] + 0.5 * m["patient_dice_mean"]
            print(
                f"[{tag}] Epoch {ep:02d}/{epochs:02d} | tr_loss={loss_sum / max(seen, 1):.4f} "
                f"| val_global_Dice={m['global_tumour_dice']:.4f} | val_pat_Dice={m['patient_dice_mean']:.4f} (thr={thr})"
            )
            if sc > best_score:
                best_score, best_thr = sc, thr
                best_state = _unwrap_sd(model)

    clean = _build_model(use_imagenet=False, device=None)
    clean.load_state_dict(best_state)
    ds_tr._cache.clear()
    del loader, ds_tr, optimizer, scheduler, scaler, model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return clean, best_score, best_thr


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=18)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--img-size", type=int, default=384)
    parser.add_argument("--n-folds", type=int, default=3)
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

    if args.synthetic_smoke:
        syn = generate_synthetic_lits_v5(root / "data" / "syn_lits_v5", n_vols=12, shape=(96, 96, 20), seed=args.seed)
        df_all = collect_all_lits_volumes([syn])
        cache_dir = root / "data" / "syn_lits_v5_cache"
    else:
        roots = resolve_lits_roots()
        print("Found LiTS roots:", [str(r) for r in roots])
        df_all = collect_all_lits_volumes(roots)
        cache_dir = Path("/tmp/liver_v5_roi_cache")

    print(f"[1/3] Pre-caching Liver-ROI crops ({len(df_all)} paired volumes, {args.img_size}x{args.img_size}, 2-window float16)...")
    if len(df_all) == 0:
        raise RuntimeError(
            "Found 0 paired (volume-*, segmentation-*) LiTS volumes! "
            "Check that BOTH 'andrewmvd/liver-tumor-segmentation' and 'andrewmvd/liver-tumor-segmentation-part-2' are attached."
        )
    slice_all, vol_paths, eda = precache_liver_roi_volumes(df_all, cache_dir=cache_dir, img_size=args.img_size, seed=args.seed)
    valid_pids = sorted(vol_paths.keys())
    if len(valid_pids) < args.n_folds + 2:
        raise RuntimeError(f"Only {len(valid_pids)} valid cached liver volumes found; need >= {args.n_folds + 2}.")
    dev_pids_list, te_pids = train_test_split(valid_pids, test_size=0.15, random_state=args.seed)
    assert set(dev_pids_list).isdisjoint(set(te_pids))
    eda["n_dev_patients"] = len(dev_pids_list)
    eda["n_locked_test_patients"] = len(te_pids)
    save_json(eda, reports_dir / "liver_v5_eda.json")
    print("[EDA]:", eda)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dev_pids = np.array(dev_pids_list)
    kf = KFold(n_splits=args.n_folds, shuffle=True, random_state=args.seed)
    use_imagenet = not args.no_imagenet_weights

    ckpt_paths: List[Path] = []
    fold_scores, fold_thrs = [], []
    print(f"[2/3] Training {args.n_folds}-Fold Patient-Grouped CV (SMP U-Net++ ResNet34+scSE, GPUs={torch.cuda.device_count()})...")
    for f_idx, (tr_i, va_i) in enumerate(kf.split(dev_pids), start=1):
        tr_p = set(dev_pids[tr_i].tolist())
        va_p = dev_pids[va_i].tolist()
        assert tr_p.isdisjoint(set(va_p)) and tr_p.isdisjoint(set(te_pids))
        s_tr = slice_all.loc[slice_all["patient_id"].isin(tr_p)].copy()
        m_f, sc, thr = train_fold(s_tr, va_p, vol_paths, args.epochs, args.batch_size, device, use_imagenet, args.seed + f_idx, f"Fold{f_idx}")
        cp = models_dir / f"liver_v5_roi_tumour_fold{f_idx}.pt"
        torch.save({"state_dict": m_f.state_dict()}, cp)
        ckpt_paths.append(cp)
        fold_scores.append(round(sc, 4))
        fold_thrs.append(thr)
        del m_f, s_tr
        gc.collect()

    opt_thr = round(float(np.mean(fold_thrs)), 2)
    print(f"[3/3] Evaluating {args.n_folds}-Fold Ensemble ONCE on {len(te_pids)} locked Test patients (thr={opt_thr})...")
    ens_gpu = []
    for cp in ckpt_paths:
        mm = _build_model(use_imagenet=False, device=None)
        mm.load_state_dict(torch.load(cp, map_location="cpu")["state_dict"])
        ens_gpu.append(mm.to(device))

    ens_res, _ = evaluate_tumour_3d(ens_gpu, te_pids, vol_paths, device, fixed_thr=opt_thr, include_hd95=True)
    res_df = pd.DataFrame([{"model": f"Stage2_LiverROI_UNetPP_{args.n_folds}Fold_Ensemble", **ens_res}])
    res_df.to_csv(reports_dir / "liver_v5_benchmark.csv", index=False)
    save_json(
        {"cv_scores": fold_scores, "cv_mean": round(float(np.mean(fold_scores)), 4), "optimal_thr": opt_thr, "n_total_paired": len(valid_pids)},
        reports_dir / "liver_v5_cv_summary.json",
    )
    print("\n=== Locked Untouched Test Benchmark (Stage 4 v5 Liver-ROI Tumour Cascade) ===")
    print(res_df.to_string(index=False))


if __name__ == "__main__":
    main()
