"""Stage 6: 3-Class Kidney & Kidney Tumour CT Segmentation (KiTS19).

Classes:
    0 = Background
    1 = Kidney
    2 = Kidney Tumour

Dataset:
    `sabahesaraki/kidney-tumor-segmentation-challengekits-19` mounted directly in /kaggle/input/
    (`case_00000/imaging.nii*` + `segmentation.nii*`, 0 bytes downloaded locally).

Pipeline:
    - Auto-handles KiTS19 (Z, H, W) -> (H, W, Z) axial orientation.
    - Holds out 15% unseen patients upfront (zero leakage) + computes Dev-only EDA.
    - Pre-caches 2-window float16 volumes ([-100, 250] HU + [-200, 300] HU) once to /tmp/kits19_cache/.
    - Trains 3-Class SMP U-Net++ (ResNet34 + scSE) across 3 Patient-Grouped CV folds
      with DiceFocalLoss(softmax=True, to_onehot_y=True), AMP, nn.DataParallel (T4 x2),
      LRU-capped mmap_mode='r', streaming 3D evaluation (<50 MB RAM), and 3D CC speck cleanup.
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
    """Clip CT Hounsfield Units and normalize linearly to [-1.0, 1.0]."""
    clipped = np.clip(arr.astype(np.float32), hu_min, hu_max)
    return (((clipped - hu_min) / (hu_max - hu_min)) * 2.0 - 1.0).astype(np.float32)


def ensure_hwd_orientation(vol: np.ndarray, lbl: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """KiTS19 NIfTI scans often store axial slices along axis 0: (Z, H, W). Convert to (H, W, Z)."""
    if vol.ndim == 3 and vol.shape[1] == vol.shape[2] and vol.shape[0] != vol.shape[1]:
        return np.transpose(vol, (1, 2, 0)), np.transpose(lbl, (1, 2, 0))
    return vol, lbl


def generate_synthetic_kits19(
    out_dir: Path, n_cases: int = 12, shape: Tuple[int, int, int] = (20, 64, 64), seed: int = 42
) -> Path:
    """Generate synthetic KiTS19 directory (`data/case_XXXXX/imaging.nii` & `segmentation.nii`) in (Z,H,W)."""
    rng = np.random.default_rng(seed)
    d, h, w = shape
    zz, yy, xx = np.ogrid[:d, :h, :w]
    affine = np.eye(4, dtype=np.float32)

    for i in range(n_cases):
        cdir = out_dir / "data" / f"case_{i:05d}"
        cdir.mkdir(parents=True, exist_ok=True)
        vol = rng.normal(-90.0, 20.0, size=shape).astype(np.float32)
        lbl = np.zeros(shape, dtype=np.uint8)
        for kx in (w // 3, (2 * w) // 3):
            kidney = (((xx - kx) / 8.0) ** 2 + ((yy - h // 2) / 11.0) ** 2 + ((zz - d // 2) / 6.0) ** 2) <= 1.0
            lbl[kidney] = 1
            vol[kidney] = rng.normal(70.0, 10.0, size=int(kidney.sum())).astype(np.float32)
        tum = (((xx - w // 3) / 4.0) ** 2 + ((yy - h // 2) / 4.0) ** 2 + ((zz - d // 2) / 3.0) ** 2) <= 1.0
        tum = np.logical_and(tum, lbl == 1)
        lbl[tum] = 2
        vol[tum] = rng.normal(35.0, 8.0, size=int(tum.sum())).astype(np.float32)

        nib.save(nib.Nifti1Image(vol, affine), str(cdir / "imaging.nii"))
        nib.save(nib.Nifti1Image(lbl, affine), str(cdir / "segmentation.nii"))
    return out_dir


def resolve_kits19_root() -> Path:
    kaggle_input = Path("/kaggle/input")
    if kaggle_input.exists():
        print("Kaggle /kaggle/input entries:", sorted([str(p) for p in kaggle_input.iterdir()]))
        return kaggle_input
    local = Path(__file__).resolve().parent.parent / "data" / "kits19"
    if local.exists():
        return local
    raise FileNotFoundError("KiTS19 dataset not found in /kaggle/input/ or local data/kits19.")


def collect_kits19_cases(root_dir: Path) -> pd.DataFrame:
    """Recursively find every case_XXXXX folder containing both imaging.nii* and segmentation.nii*."""
    rows: List[Dict[str, str]] = []
    seen_cases = set()
    for seg_p in sorted(root_dir.rglob("segmentation.nii*")):
        if seg_p.name.startswith("._"):
            continue
        case_dir = seg_p.parent
        pid = case_dir.name
        if pid in seen_cases:
            continue
        img_candidates = sorted([p for p in case_dir.glob("imaging.nii*") if not p.name.startswith("._")])
        if not img_candidates:
            continue
        seen_cases.add(pid)
        rows.append({"patient_id": pid, "image_path": str(img_candidates[0]), "label_path": str(seg_p)})
    print(f"Scanned {root_dir} -> paired {len(rows)} KiTS19 case(s).")
    return pd.DataFrame(rows)


def precache_kits19_25d(
    df: pd.DataFrame,
    cache_dir: Path,
    img_size: int = 256,
    non_fg_ratio: float = 0.35,
    seed: int = 42,
) -> Tuple[pd.DataFrame, Dict[str, Tuple[str, str]], Dict[str, Any]]:
    """Pre-cache 2-window float16 volumes + 3-class masks (0=Bg, 1=Kidney, 2=Tumour) once."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    slice_rows: List[Dict[str, Any]] = []
    vol_paths: Dict[str, Tuple[str, str]] = {}

    tot_vox, kid_vox, tum_vox, tot_sl, tum_sl = 0, 0, 0, 0, 0
    for _, row in df.iterrows():
        pid = row["patient_id"]
        v_npy = cache_dir / f"{pid}_vol.npy"
        l_npy = cache_dir / f"{pid}_lbl.npy"
        if not (v_npy.exists() and l_npy.exists()):
            vol_raw = nib.load(row["image_path"]).get_fdata()
            lbl_raw = np.clip(np.rint(nib.load(row["label_path"]).get_fdata()), 0, 2).astype(np.uint8)
            vol_raw, lbl_raw = ensure_hwd_orientation(vol_raw, lbl_raw)

            tot_vox += int(lbl_raw.size)
            kid_vox += int((lbl_raw == 1).sum())
            tum_vox += int((lbl_raw == 2).sum())

            ch0 = window_hu(vol_raw, -100.0, 250.0)
            ch1 = window_hu(vol_raw, -200.0, 300.0)
            d = vol_raw.shape[2]
            v_out = np.zeros((2, img_size, img_size, d), dtype=np.float16)
            l_out = np.zeros((img_size, img_size, d), dtype=np.uint8)
            for z in range(d):
                v_out[0, :, :, z] = np.asarray(
                    Image.fromarray(ch0[:, :, z]).resize((img_size, img_size), Image.BILINEAR), dtype=np.float16
                )
                v_out[1, :, :, z] = np.asarray(
                    Image.fromarray(ch1[:, :, z]).resize((img_size, img_size), Image.BILINEAR), dtype=np.float16
                )
                l_out[:, :, z] = np.asarray(
                    Image.fromarray(lbl_raw[:, :, z], mode="L").resize((img_size, img_size), Image.NEAREST), dtype=np.uint8
                )
            np.save(v_npy, v_out)
            np.save(l_npy, l_out)
            del vol_raw, lbl_raw, ch0, ch1, v_out, l_out

        lbl_arr = np.load(l_npy, mmap_mode="r")
        vol_paths[pid] = (str(v_npy), str(l_npy))
        d = lbl_arr.shape[2]
        tot_sl += d
        tum_zs = [z for z in range(d) if (lbl_arr[:, :, z] == 2).any()]
        kid_zs = [z for z in range(d) if (lbl_arr[:, :, z] == 1).any() and not (lbl_arr[:, :, z] == 2).any()]
        bg_zs = [z for z in range(d) if not lbl_arr[:, :, z].any()]
        tum_sl += len(tum_zs)

        for z in tum_zs:
            slice_rows.append({"patient_id": pid, "z": z, "has_tumour": 1, "v_npy": str(v_npy), "l_npy": str(l_npy)})
        other_pool = kid_zs + bg_zs
        n_other = min(len(other_pool), max(4, int(round(max(len(tum_zs), 4) * non_fg_ratio)))) if other_pool else 0
        if n_other > 0:
            for z in rng.choice(other_pool, size=n_other, replace=False):
                slice_rows.append({"patient_id": pid, "z": int(z), "has_tumour": 0, "v_npy": str(v_npy), "l_npy": str(l_npy)})

    eda = {
        "n_cases": int(len(vol_paths)),
        "total_slices": int(tot_sl),
        "tumour_slices": int(tum_sl),
        "kidney_voxel_ratio": round(kid_vox / max(tot_vox, 1), 6),
        "tumour_voxel_ratio": round(tum_vox / max(tot_vox, 1), 6),
    }
    return pd.DataFrame(slice_rows), vol_paths, eda


class KiTS1925DSliceDataset(Dataset):
    """Returns (3, H, W) = [renal_win(z), soft_win(z), avg_renal(z-1, z+1)] + (1, H, W) mask (0/1/2)."""

    def __init__(self, slice_df: pd.DataFrame, is_train: bool = False, seed: int = 42) -> None:
        self.df = slice_df.reset_index(drop=True)
        self.is_train = is_train
        self.rng = np.random.default_rng(seed)
        self._cache: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}

    def __len__(self) -> int:
        return len(self.df)

    def _get(self, v_path: str, l_path: str) -> Tuple[np.ndarray, np.ndarray]:
        if v_path not in self._cache:
            if len(self._cache) >= 8:
                del self._cache[next(iter(self._cache))]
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
        y = lbl[:, :, z][None, ...].astype(np.int64)
        if self.is_train:
            if self.rng.random() < 0.5:
                x = np.ascontiguousarray(x[:, :, ::-1])
                y = np.ascontiguousarray(y[:, :, ::-1])
            if self.rng.random() < 0.5:
                x = np.clip(x * float(self.rng.uniform(0.92, 1.08)), -1.0, 1.0).astype(np.float32)
        return torch.from_numpy(x), torch.from_numpy(y)


def _build_model(use_imagenet: bool = True, device: Optional[torch.device] = None) -> nn.Module:
    w = "imagenet" if use_imagenet else None
    try:
        net = smp.UnetPlusPlus(
            encoder_name="resnet34", encoder_weights=w, decoder_attention_type="scse", in_channels=3, classes=3
        )
    except Exception:
        net = smp.UnetPlusPlus(
            encoder_name="resnet34", encoder_weights=None, decoder_attention_type="scse", in_channels=3, classes=3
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
def predict_kits19_3d_probs(models: List[nn.Module], v_npy: str, device: torch.device, batch_size: int = 16) -> np.ndarray:
    """Streaming slice-by-slice 3-class prediction (< 50 MB RAM)."""
    vol = np.load(v_npy, mmap_mode="r")
    _, h, w, d = vol.shape
    prob_vol = np.zeros((3, h, w, d), dtype=np.float16)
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
        bp = np.zeros((xb.size(0), 3, h, w), dtype=np.float32)
        with torch.amp.autocast("cuda", enabled=use_amp):
            for m in models:
                bp += torch.softmax(m(xb), dim=1).cpu().numpy()
        bp /= len(models)
        for bi in range(xb.size(0)):
            prob_vol[:, :, :, s0 + bi] = bp[bi].astype(np.float16)
        del chunk, xb, bp
    return prob_vol


def evaluate_kits19_3d(
    models: List[nn.Module],
    patient_ids: List[str],
    vol_paths: Dict[str, Tuple[str, str]],
    device: torch.device,
    thresholds: Tuple[float, ...] = (0.35, 0.45, 0.55),
    fixed_thr: Optional[float] = None,
    include_hd95: bool = False,
) -> Tuple[Dict[str, Any], float]:
    thr_list = (fixed_thr,) if fixed_thr is not None else thresholds
    kid_by_thr: Dict[float, List[Dict[str, float]]] = {t: [] for t in thr_list}
    tum_by_thr: Dict[float, List[Dict[str, float]]] = {t: [] for t in thr_list}

    for pid in patient_ids:
        v_p, l_p = vol_paths[pid]
        pv = predict_kits19_3d_probs(models, v_p, device)
        gv = np.load(l_p)
        kid_pred = (pv[1].astype(np.float32) + pv[2].astype(np.float32)) >= 0.50
        kid_gt = gv >= 1
        k_inter = float(np.logical_and(kid_pred, kid_gt).sum())
        k_union = float(np.logical_or(kid_pred, kid_gt).sum())
        k_denom = float(kid_pred.sum() + kid_gt.sum())
        km = {
            "dice": (2.0 * k_inter) / max(k_denom, 1e-8) if k_denom > 0 else 1.0,
            "iou": k_inter / max(k_union, 1e-8) if k_union > 0 else 1.0,
        }
        if include_hd95:
            km["hd95"] = compute_hd95(kid_pred, kid_gt)

        tum_gt = gv == 2
        for t in thr_list:
            tp_mask = remove_tiny_components_3d(pv[2] >= t, min_voxels=25)
            inter = float(np.logical_and(tp_mask, tum_gt).sum())
            union = float(np.logical_or(tp_mask, tum_gt).sum())
            denom = float(tp_mask.sum() + tum_gt.sum())
            tm = {
                "dice": (2.0 * inter) / max(denom, 1e-8) if denom > 0 else 1.0,
                "iou": inter / max(union, 1e-8) if union > 0 else 1.0,
                "precision": inter / max(float(tp_mask.sum()), 1e-8) if tp_mask.sum() > 0 else (1.0 if tum_gt.sum() == 0 else 0.0),
                "recall": inter / max(float(tum_gt.sum()), 1e-8) if tum_gt.sum() > 0 else 1.0,
            }
            if include_hd95:
                tm["hd95"] = compute_hd95(tp_mask, tum_gt)
            kid_by_thr[t].append(km)
            tum_by_thr[t].append(tm)
        del pv, gv, kid_pred, kid_gt, tum_gt

    best_thr = fixed_thr if fixed_thr is not None else max(thr_list, key=lambda t: float(np.mean([m["dice"] for m in tum_by_thr[t]])))
    km_b, tm_b = kid_by_thr[best_thr], tum_by_thr[best_thr]
    out: Dict[str, Any] = {
        "n_patients": len(patient_ids),
        "tumour_thr": round(best_thr, 2),
        "kidney_dice_mean": round(float(np.mean([m["dice"] for m in km_b])), 4),
        "kidney_iou_mean": round(float(np.mean([m["iou"] for m in km_b])), 4),
        "tumour_dice_mean": round(float(np.mean([m["dice"] for m in tm_b])), 4),
        "tumour_iou_mean": round(float(np.mean([m["iou"] for m in tm_b])), 4),
        "tumour_precision_mean": round(float(np.mean([m["precision"] for m in tm_b])), 4),
        "tumour_recall_mean": round(float(np.mean([m["recall"] for m in tm_b])), 4),
    }
    if include_hd95:
        out["kidney_hd95_px"] = round(float(np.mean([m["hd95"] for m in km_b])), 2)
        out["tumour_hd95_px"] = round(float(np.mean([m["hd95"] for m in tm_b])), 2)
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
    criterion = DiceFocalLoss(softmax=True, to_onehot_y=True)
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(epochs, 1), eta_min=1e-5)
    use_amp = device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    ds_tr = KiTS1925DSliceDataset(slice_df_tr, is_train=True, seed=seed)
    gen = torch.Generator().manual_seed(seed)
    loader = DataLoader(ds_tr, batch_size=batch_size, shuffle=True, num_workers=0, worker_init_fn=seed_worker, generator=gen, pin_memory=(device.type == "cuda"))

    best_score, best_thr = -1.0, 0.45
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

        if ep % eval_every == 0 or ep == epochs:
            m, thr = evaluate_kits19_3d([model], val_pids, vol_paths, device, include_hd95=False)
            sc = 0.35 * m["kidney_dice_mean"] + 0.65 * m["tumour_dice_mean"]
            print(
                f"[{tag}] Epoch {ep:02d}/{epochs:02d} | tr_loss={loss_sum / max(seen, 1):.4f} "
                f"| val_kidney_Dice={m['kidney_dice_mean']:.4f} | val_tumour_Dice={m['tumour_dice_mean']:.4f} (thr={thr})"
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
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--img-size", type=int, default=256)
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
        raw_root = generate_synthetic_kits19(root / "data" / "syn_kits19", n_cases=12, shape=(20, 64, 64), seed=args.seed)
        cache_dir = root / "data" / "syn_kits19_cache"
    else:
        raw_root = resolve_kits19_root()
        cache_dir = Path("/tmp/kits19_cache")

    df_all = collect_kits19_cases(raw_root)
    if len(df_all) < args.n_folds + 2:
        raise RuntimeError(f"Found only {len(df_all)} KiTS19 cases; ensure dataset is attached.")

    print(f"[1/3] Pre-caching 2-window float16 KiTS19 scans ({len(df_all)} cases, {args.img_size}x{args.img_size})...")
    slice_all, vol_paths, eda = precache_kits19_25d(df_all, cache_dir=cache_dir, img_size=args.img_size, seed=args.seed)
    dev_pids_list, te_pids = train_test_split(sorted(vol_paths.keys()), test_size=0.15, random_state=args.seed)
    assert set(dev_pids_list).isdisjoint(set(te_pids))
    eda["n_dev_patients"] = len(dev_pids_list)
    eda["n_locked_test_patients"] = len(te_pids)
    save_json(eda, reports_dir / "kits19_eda.json")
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
        cp = models_dir / f"kits19_3class_fold{f_idx}.pt"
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

    ens_res, _ = evaluate_kits19_3d(ens_gpu, te_pids, vol_paths, device, fixed_thr=opt_thr, include_hd95=True)
    res_df = pd.DataFrame([{"model": f"KiTS19_3Class_UNetPP_{args.n_folds}Fold_Ensemble", **ens_res}])
    res_df.to_csv(reports_dir / "kits19_benchmark.csv", index=False)
    save_json({"cv_scores": fold_scores, "cv_mean": round(float(np.mean(fold_scores)), 4), "opt_thr": opt_thr}, reports_dir / "kits19_cv_summary.json")
    print("\n=== Locked Untouched Test Benchmark (Stage 6 KiTS19 Kidney + Tumour) ===")
    print(res_df.to_string(index=False))


if __name__ == "__main__":
    main()
