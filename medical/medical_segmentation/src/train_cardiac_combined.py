"""Unified Zero-Leakage Multi-Centre Cardiac MRI Segmentation (ACDC + M&Ms Combined).

Classes (canonicalized across BOTH datasets):
    0 = Background
    1 = Right Ventricle (RV)
    2 = Myocardium (MYO)
    3 = Left Ventricle (LV)

Label Alignment (critical — prevents silent inversion):
    - ACDC (`patientXXX_frameYY_gt.nii*`): 1=RV, 2=MYO, 3=LV (kept as-is)
    - M&Ms (`*_sa_gt.nii*`):               1=LV, 2=MYO, 3=RV (remapped 1<->3 to match ACDC)

Zero-Leakage Guarantee:
    - Every patient gets a unique global key: `acdc:<patient_id>` or `mnms:<patient_id>`.
    - ED & ES frames of the same patient NEVER cross between Dev / CV folds / Locked Test.
    - Official `testing` patients from both ACDC and M&Ms are held out as Locked Test.
    - Reports overall metrics + per-dataset (ACDC vs M&Ms) + per-vendor (A/B/C/D) breakdown.
    - NOTE: Task02_Heart (Left Atrium only) is intentionally excluded because it has a
      different anatomical label schema (single chamber LA, no RV/MYO/LV).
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
from sklearn.model_selection import KFold, train_test_split
from torch.utils.data import DataLoader, Dataset

from dataset_cxr import save_json, seed_everything, seed_worker
from metrics_seg import compute_hd95
from train_cardiac_acdc import collect_acdc_frames, generate_synthetic_acdc, normalize_acdc_mri
from train_mnms_multivendor import (
    DEFAULT_MNMS_GDRIVE_FOLDER,
    _extract_labeled_frames,
    canonicalize_cardiac_labels,
    collect_mnms_scans,
    generate_synthetic_mnms,
    resolve_mnms_dir,
)


def _find_acdc_dir(explicit: Optional[str] = None) -> Optional[Path]:
    if explicit and Path(explicit).exists():
        return Path(explicit)
    kaggle_input = Path("/kaggle/input")
    if kaggle_input.exists():
        cand = kaggle_input / "automated-cardiac-diagnosis-challenge-miccai17"
        if cand.exists() and any(cand.rglob("patient*_frame*_gt.nii*")):
            return cand
        for p in sorted(kaggle_input.iterdir()):
            if p.is_dir() and any(p.rglob("patient*_frame*_gt.nii*")):
                return p
    local = Path(__file__).resolve().parent.parent / "data" / "acdc"
    if local.exists() and any(local.rglob("patient*_frame*_gt.nii*")):
        return local
    return None


def precache_combined_frames(
    acdc_dir: Optional[Path],
    mnms_dir: Optional[Path],
    cache_dir: Path,
    img_size: int = 256,
) -> Tuple[pd.DataFrame, pd.DataFrame, Dict[str, Dict[str, str]]]:
    """Pre-cache all ACDC + M&Ms annotated 3D frames as float16 .npy with unified labels.

    Returns:
        patients_df: One row per unique global patient (`patient_key`, `dataset`, `vendor`, `split`).
        slices_df:   One row per axial training slice.
        frame_meta:  Mapping `frame_id` -> `{v_npy, l_npy, patient_key, dataset, vendor, split}`.
    """
    cache_dir.mkdir(parents=True, exist_ok=True)
    patient_rows: Dict[str, Dict[str, str]] = {}
    slice_rows: List[Dict[str, Any]] = []
    frame_meta: Dict[str, Dict[str, str]] = {}

    def _save_frame(
        fid: str, pkey: str, dataset: str, vendor: str, split: str, img3d: np.ndarray, gt3d: np.ndarray, label_order: str
    ) -> None:
        v_npy = cache_dir / f"{fid}_vol.npy"
        l_npy = cache_dir / f"{fid}_lbl.npy"
        if not (v_npy.exists() and l_npy.exists()):
            vol_n = normalize_acdc_mri(img3d)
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
        patient_rows[pkey] = {"patient_key": pkey, "dataset": dataset, "vendor": vendor, "split": split}
        frame_meta[fid] = {
            "v_npy": str(v_npy),
            "l_npy": str(l_npy),
            "patient_key": pkey,
            "dataset": dataset,
            "vendor": vendor,
            "split": split,
        }
        for z in range(lbl_arr.shape[2]):
            slice_rows.append(
                {
                    "frame_id": fid,
                    "patient_key": pkey,
                    "dataset": dataset,
                    "vendor": vendor,
                    "z": z,
                    "v_npy": str(v_npy),
                    "l_npy": str(l_npy),
                }
            )

    # 1. ACDC (native 1=RV, 2=MYO, 3=LV, Siemens)
    if acdc_dir is not None:
        df_acdc = collect_acdc_frames(acdc_dir)
        for _, r in df_acdc.iterrows():
            fid = f"acdc_{r['frame_id']}"
            pkey = f"acdc:{r['patient_id']}"
            img3d = nib.load(r["image_path"]).get_fdata()
            gt3d = nib.load(r["label_path"]).get_fdata()
            _save_frame(fid, pkey, "ACDC", "Siemens_ACDC", r["split"], img3d, gt3d, label_order="acdc")
            del img3d, gt3d

    # 2. M&Ms (native 1=LV, 2=MYO, 3=RV -> remapped 1<->3 to canonical)
    if mnms_dir is not None:
        df_mnms = collect_mnms_scans(mnms_dir)
        for _, r in df_mnms.iterrows():
            pkey = f"mnms:{r['patient_id']}"
            ed = None if pd.isna(r["ed"]) else int(r["ed"])
            es = None if pd.isna(r["es"]) else int(r["es"])
            vol_gt = nib.load(r["label_path"]).get_fdata()
            vol_img = nib.load(r["image_path"]).get_fdata()
            for tag, img3d, gt3d in _extract_labeled_frames(vol_img, vol_gt, ed, es):
                fid = f"mnms_{r['patient_id']}_{tag}"
                _save_frame(fid, pkey, "MNMS", str(r["vendor"]), r["split"], img3d, gt3d, label_order="mnms")
            del vol_img, vol_gt

    return pd.DataFrame(list(patient_rows.values())), pd.DataFrame(slice_rows), frame_meta


def split_combined_patients(patients_df: pd.DataFrame, seed: int = 42) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Zero-leakage patient-level split preserving official Testing sets per dataset."""
    dev_parts, te_parts = [], []
    for ds_name, grp in patients_df.groupby("dataset"):
        has_tr = (grp["split"] != "testing").any()
        has_te = (grp["split"] == "testing").any()
        if has_tr and has_te:
            dev_parts.append(grp.loc[grp["split"] != "testing"])
            te_parts.append(grp.loc[grp["split"] == "testing"])
        else:
            strat = grp["vendor"] if grp["vendor"].nunique() > 1 and grp["vendor"].value_counts().min() >= 2 else None
            d_p, t_p = train_test_split(grp, test_size=0.15, random_state=seed, stratify=strat)
            dev_parts.append(d_p)
            te_parts.append(t_p)
    dev_df = pd.concat(dev_parts, ignore_index=True)
    te_df = pd.concat(te_parts, ignore_index=True)
    assert set(dev_df["patient_key"]).isdisjoint(set(te_df["patient_key"]))
    return dev_df, te_df


class CombinedCardiac25DDataset(Dataset):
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
                x = np.clip(x * float(self.rng.uniform(0.90, 1.10)), -1.0, 1.0).astype(np.float32)
        return torch.from_numpy(x), torch.from_numpy(y)


def _build_model(use_imagenet: bool = True, init_ckpt: Optional[str] = None, device: Optional[torch.device] = None) -> nn.Module:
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
def _predict_probs(models: List[nn.Module], v_npy: str, device: torch.device, batch_size: int = 32) -> np.ndarray:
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


def evaluate_frames(
    models: List[nn.Module],
    frame_ids: List[str],
    frame_meta: Dict[str, Dict[str, str]],
    device: torch.device,
    include_hd95: bool = False,
) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    rows: List[Dict[str, Any]] = []
    for fid in frame_ids:
        meta = frame_meta[fid]
        pv = _predict_probs(models, meta["v_npy"], device)
        pred = np.argmax(pv, axis=0)
        gt = np.load(meta["l_npy"])
        rec: Dict[str, Any] = {"frame_id": fid, "dataset": meta["dataset"], "vendor": meta["vendor"]}
        for c, cname in ((1, "rv"), (2, "myo"), (3, "lv")):
            pb, gv = (pred == c), (gt == c)
            inter = float(np.logical_and(pb, gv).sum())
            denom = float(pb.sum() + gv.sum())
            rec[f"dice_{cname}"] = (2.0 * inter) / max(denom, 1e-8) if denom > 0 else 1.0
            if include_hd95:
                rec[f"hd95_{cname}"] = compute_hd95(pb, gv)
        rec["mean_dice"] = (rec["dice_rv"] + rec["dice_myo"] + rec["dice_lv"]) / 3.0
        rows.append(rec)
        del pv, pred, gt

    pdf = pd.DataFrame(rows)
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

    breakdown: List[Dict[str, Any]] = []
    for (ds_name, v_name), grp in pdf.groupby(["dataset", "vendor"]):
        breakdown.append(
            {
                "dataset": str(ds_name),
                "vendor": str(v_name),
                "n_frames": int(len(grp)),
                "dice_rv": round(float(grp["dice_rv"].mean()), 4),
                "dice_myo": round(float(grp["dice_myo"].mean()), 4),
                "dice_lv": round(float(grp["dice_lv"].mean()), 4),
                "mean_dice": round(float(grp["mean_dice"].mean()), 4),
            }
        )
    return summary, breakdown


def train_fold(
    slice_df_tr: pd.DataFrame,
    val_fids: Optional[List[str]],
    frame_meta: Dict[str, Dict[str, str]],
    epochs: int,
    batch_size: int,
    device: torch.device,
    use_imagenet: bool,
    init_ckpt: Optional[str],
    seed: int,
    tag: str,
) -> Tuple[nn.Module, int, float]:
    model = _build_model(use_imagenet=use_imagenet, init_ckpt=init_ckpt, device=device)
    criterion = DiceFocalLoss(softmax=True, to_onehot_y=True)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1.5e-4 if init_ckpt else 3e-4, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(epochs, 1), eta_min=1e-5)
    use_amp = device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    ds_tr = CombinedCardiac25DDataset(slice_df_tr, is_train=True, seed=seed)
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
            m, _ = evaluate_frames([model], val_fids, frame_meta, device, include_hd95=False)
            print(f"[{tag}] Epoch {ep:02d}/{epochs:02d} | tr_loss={loss_sum / max(seen, 1):.4f} | val_mean={m['mean_dice']:.4f} (RV={m['dice_rv']:.4f}, MYO={m['dice_myo']:.4f}, LV={m['dice_lv']:.4f})")
            if m["mean_dice"] > best_d:
                best_d, best_ep = m["mean_dice"], ep
                best_state = _unwrap_sd(model)
        elif val_fids is None and (ep % eval_every == 0 or ep == epochs):
            print(f"[{tag}] Epoch {ep:02d}/{epochs:02d} | tr_loss={loss_sum / max(seen, 1):.4f} (Full Dev Refit)")

    clean = _build_model(use_imagenet=False, init_ckpt=None, device=None)
    clean.load_state_dict(best_state if val_fids is not None else _unwrap_sd(model))
    ds_tr._cache.clear()
    del loader, ds_tr, optimizer, scheduler, scaler, model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return clean, best_ep, best_d


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--acdc-dir", type=str, default=None)
    parser.add_argument("--mnms-dir", type=str, default=None)
    parser.add_argument("--output-dir", type=str, default=None, help="Optional persistent output dir (e.g. /content/drive/MyDrive/cardiac_outputs).")
    parser.add_argument("--gdrive-folder-id", type=str, default=DEFAULT_MNMS_GDRIVE_FOLDER)
    parser.add_argument("--acdc-ckpt", type=str, default=None)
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
    out_base = Path(args.output_dir) if args.output_dir else root
    models_dir, reports_dir = out_base / "models", out_base / "reports"
    models_dir.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)

    if args.synthetic_smoke:
        acdc_dir = generate_synthetic_acdc(root / "data" / "syn_comb_acdc", n_patients=8, shape=(64, 64, 8), seed=args.seed)
        mnms_dir = generate_synthetic_mnms(root / "data" / "syn_comb_mnms", n_patients=8, shape=(64, 64, 8, 6), seed=args.seed + 1)
        cache_dir = root / "data" / "syn_comb_cardiac_cache"
    else:
        acdc_dir = _find_acdc_dir(args.acdc_dir)
        mnms_dir = resolve_mnms_dir(args.gdrive_folder_id, args.mnms_dir)
        cache_dir = Path("/tmp/cardiac_combined_cache")

    print(f"[1/4] Pre-caching unified ACDC ({acdc_dir}) + M&Ms ({mnms_dir}) frames (img_size={args.img_size})...")
    patients_df, slices_df, frame_meta = precache_combined_frames(acdc_dir, mnms_dir, cache_dir=cache_dir, img_size=args.img_size)
    dev_df, te_df = split_combined_patients(patients_df, seed=args.seed)
    assert set(dev_df["patient_key"]).isdisjoint(set(te_df["patient_key"]))

    eda = {
        "n_total_patients": int(len(patients_df)),
        "n_dev_patients": int(len(dev_df)),
        "n_locked_test_patients": int(len(te_df)),
        "dataset_counts_dev": {str(k): int(v) for k, v in dev_df["dataset"].value_counts().to_dict().items()},
        "dataset_counts_test": {str(k): int(v) for k, v in te_df["dataset"].value_counts().to_dict().items()},
        "vendor_counts_dev": {str(k): int(v) for k, v in dev_df["vendor"].value_counts().to_dict().items()},
        "n_cached_frames": int(len(frame_meta)),
    }
    save_json(eda, reports_dir / "cardiac_combined_eda.json")
    print("[EDA]:", eda)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dev_pkeys = np.array(sorted(dev_df["patient_key"].tolist()))
    te_pkeys = set(te_df["patient_key"].tolist())
    te_fids = sorted([fid for fid, m in frame_meta.items() if m["patient_key"] in te_pkeys])
    benchmark_rows: List[Dict[str, Any]] = []
    breakdown_rows: List[Dict[str, Any]] = []

    if args.acdc_ckpt and Path(args.acdc_ckpt).exists():
        print(f"[Zero-Shot] Evaluating ACDC-only checkpoint on combined locked Test ({len(te_fids)} frames)...")
        m_zs = _build_model(use_imagenet=False, init_ckpt=args.acdc_ckpt, device=device)
        zs_res, zs_bd = evaluate_frames([m_zs], te_fids, frame_meta, device, include_hd95=True)
        benchmark_rows.append({"model": "ZeroShot_ACDC_Only", **zs_res})
        breakdown_rows.extend([{"model": "ZeroShot_ACDC_Only", **b} for b in zs_bd])
        del m_zs
        gc.collect()

    print(f"[2/4] Running {args.n_folds}-Fold Patient-Grouped CV on Combined ACDC+M&Ms (GPUs={torch.cuda.device_count()})...")
    kf = KFold(n_splits=args.n_folds, shuffle=True, random_state=args.seed)
    ckpt_paths: List[Path] = []
    fold_dices, fold_epochs = [], []
    use_imagenet = not args.no_imagenet_weights

    for f_idx, (tr_i, va_i) in enumerate(kf.split(dev_pkeys), start=1):
        tr_p = set(dev_pkeys[tr_i].tolist())
        va_p = set(dev_pkeys[va_i].tolist())
        assert tr_p.isdisjoint(va_p) and tr_p.isdisjoint(te_pkeys)
        s_tr = slices_df.loc[slices_df["patient_key"].isin(tr_p)].copy()
        va_fids = sorted([fid for fid, m in frame_meta.items() if m["patient_key"] in va_p])
        m_f, best_ep, best_d = train_fold(
            s_tr, va_fids, frame_meta, args.epochs, args.batch_size, device, use_imagenet, args.acdc_ckpt, args.seed + f_idx, f"Fold{f_idx}"
        )
        cp = models_dir / f"cardiac_combined_fold{f_idx}.pt"
        torch.save({"state_dict": m_f.state_dict()}, cp)
        ckpt_paths.append(cp)
        fold_dices.append(best_d)
        fold_epochs.append(best_ep)
        del m_f, s_tr
        gc.collect()

    cv_mean = round(float(np.mean(fold_dices)), 4)
    cv_std = round(float(np.std(fold_dices)), 4)
    opt_epochs = max(1, int(round(float(np.median(fold_epochs)))))

    print(f"[3/4] Refitting on ALL {len(dev_pkeys)} Dev patients for {opt_epochs} epochs...")
    s_dev = slices_df.loc[slices_df["patient_key"].isin(set(dev_pkeys.tolist()))].copy()
    refit_m, _, _ = train_fold(s_dev, None, frame_meta, opt_epochs, args.batch_size, device, use_imagenet, args.acdc_ckpt, args.seed + 99, "FullDev_Refit")
    torch.save({"state_dict": refit_m.state_dict()}, models_dir / "cardiac_combined_fulldev_refit.pt")
    refit_res, refit_bd = evaluate_frames([refit_m.to(device)], te_fids, frame_meta, device, include_hd95=True)
    del refit_m, s_dev
    gc.collect()

    print(f"[4/4] Evaluating {args.n_folds}-Fold Ensemble on combined locked Test ({len(te_fids)} frames)...")
    ens_gpu = []
    for cp in ckpt_paths:
        mm = _build_model(use_imagenet=False, init_ckpt=None, device=None)
        mm.load_state_dict(torch.load(cp, map_location="cpu")["state_dict"])
        ens_gpu.append(mm.to(device))
    ens_res, ens_bd = evaluate_frames(ens_gpu, te_fids, frame_meta, device, include_hd95=True)

    benchmark_rows.extend([
        {"model": f"SMP_25D_Combined_{args.n_folds}Fold_Ensemble", **ens_res},
        {"model": "SMP_25D_Combined_FullDev_Refit", **refit_res},
    ])
    breakdown_rows.extend([{"model": f"SMP_25D_Combined_{args.n_folds}Fold_Ensemble", **b} for b in ens_bd])
    breakdown_rows.extend([{"model": "SMP_25D_Combined_FullDev_Refit", **b} for b in refit_bd])

    res_df = pd.DataFrame(benchmark_rows)
    bd_df = pd.DataFrame(breakdown_rows)
    res_df.to_csv(reports_dir / "cardiac_combined_benchmark.csv", index=False)
    bd_df.to_csv(reports_dir / "cardiac_combined_vendor_breakdown.csv", index=False)
    save_json(
        {
            "cv_mean_dice": cv_mean,
            "cv_mean_dice_std": cv_std,
            "fold_dices": fold_dices,
            "optimal_epochs": opt_epochs,
            "dev_patients": int(len(dev_pkeys)),
            "locked_test_patients": int(len(te_df)),
            "locked_test_frames": int(len(te_fids)),
        },
        reports_dir / "cardiac_combined_cv_summary.json",
    )
    print("\n=== Locked Untouched Test Benchmark (Combined ACDC + M&Ms) ===")
    print(res_df.to_string(index=False))
    print("\n=== Per-Dataset & Per-Vendor Breakdown ===")
    print(bd_df.to_string(index=False))


if __name__ == "__main__":
    main()
