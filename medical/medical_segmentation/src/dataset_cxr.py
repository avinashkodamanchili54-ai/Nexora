"""Reproducible, leakage-safe Chest X-Ray dataset loader, SHA256 deduplicator,
patient-grouped 70/15/15 splitter, and Train-only EDA for lung segmentation.
"""

from __future__ import annotations

import hashlib
import json
import os
import random
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
from PIL import Image
from sklearn.model_selection import train_test_split


def seed_everything(seed: int = 42) -> None:
    """Enforce deterministic RNG state across Python, NumPy, PyTorch, and CUDA."""
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def seed_worker(worker_id: int) -> None:
    worker_seed = torch.initial_seed() % 2**32
    np.random.seed(worker_seed)
    random.seed(worker_seed)


def resolve_cxr_dataset_dir() -> Path:
    """Locate CXR_png + masks across local workspace or Kaggle /kaggle/input."""
    here = Path(__file__).resolve().parent.parent
    candidates = [
        here / "data" / "Lung Segmentation",
        here / "data",
        here.parent / "data" / "chest-xray-masks-and-labels" / "Lung Segmentation",
        Path("/kaggle/working/medical_segmentation/data/Lung Segmentation"),
    ]
    for c in candidates:
        if (c / "CXR_png").exists() and (c / "masks").exists():
            return c
    kaggle_input = Path("/kaggle/input")
    if kaggle_input.exists():
        for p in kaggle_input.rglob("CXR_png"):
            if (p.parent / "masks").exists():
                return p.parent
    # Fallback: auto-download via kagglehub if running inside Kaggle without attached dataset
    try:
        import kagglehub  # type: ignore

        dl_path = Path(kagglehub.dataset_download("nikhilpandey360/chest-xray-masks-and-labels"))
        for p in dl_path.rglob("CXR_png"):
            if (p.parent / "masks").exists():
                return p.parent
    except Exception:
        pass
    raise FileNotFoundError("Could not locate CXR_png and masks directories.")


def _parse_cxr_meta(stem: str) -> Tuple[str, str, int]:
    """Extract (patient_id, cohort, tb_label) from Montgomery/Shenzhen filenames."""
    # Examples: MCUCXR_0001_0, CHNCXR_0327_1
    m = re.match(r"^(MCUCXR|CHNCXR)_(\d+)_([01])$", stem)
    if m:
        prefix, pid_num, lbl = m.groups()
        cohort = "Montgomery" if prefix == "MCUCXR" else "Shenzhen"
        return f"{prefix}_{pid_num}", cohort, int(lbl)
    # Generic fallback
    parts = stem.rsplit("_", 1)
    lbl = int(parts[1]) if len(parts) == 2 and parts[1] in ("0", "1") else 0
    pid = parts[0] if len(parts) == 2 else stem
    return pid, "Other", lbl


def _file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def collect_cxr_pairs(data_dir: Optional[Path] = None) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Pair CXR_png images with masks, filter corrupt/empty masks, and deduplicate by SHA256."""
    ddir = Path(data_dir) if data_dir is not None else resolve_cxr_dataset_dir()
    img_dir = ddir / "CXR_png"
    msk_dir = ddir / "masks"

    img_files = sorted([p for p in img_dir.glob("*") if p.suffix.lower() in (".png", ".jpg", ".jpeg")])
    rows: List[Dict[str, Any]] = []
    dropped_no_mask = 0
    dropped_empty_mask = 0
    dropped_duplicate = 0
    seen_hashes: set[str] = set()

    for img_p in img_files:
        # Match either exact name or <stem>_mask.png
        cand_exact = msk_dir / img_p.name
        cand_mask = msk_dir / f"{img_p.stem}_mask{img_p.suffix}"
        cand_mask_png = msk_dir / f"{img_p.stem}_mask.png"
        msk_p = next((c for c in (cand_exact, cand_mask, cand_mask_png) if c.exists()), None)
        if msk_p is None:
            dropped_no_mask += 1
            continue

        try:
            with Image.open(msk_p) as m_im:
                m_arr = np.asarray(m_im.convert("L"))
            if int((m_arr > 0).sum()) < 20:
                dropped_empty_mask += 1
                continue
            with Image.open(img_p) as im:
                w, h = im.size
        except Exception:
            dropped_empty_mask += 1
            continue

        sha = _file_sha256(img_p)
        if sha in seen_hashes:
            dropped_duplicate += 1
            continue
        seen_hashes.add(sha)

        pid, cohort, tb_lbl = _parse_cxr_meta(img_p.stem)
        rows.append(
            {
                "image_path": str(img_p),
                "mask_path": str(msk_p),
                "stem": img_p.stem,
                "patient_id": pid,
                "cohort": cohort,
                "tb_label": tb_lbl,
                "strat_key": f"{cohort}_{tb_lbl}",
                "img_sha256": sha,
                "orig_w": w,
                "orig_h": h,
                "mask_area_ratio": round(float((m_arr > 0).mean()), 4),
            }
        )

    df = pd.DataFrame(rows)
    stats = {
        "dataset_dir": str(ddir),
        "raw_images_found": int(len(img_files)),
        "valid_unique_pairs": int(len(df)),
        "unique_patients": int(df["patient_id"].nunique()) if len(df) else 0,
        "dropped_no_mask": dropped_no_mask,
        "dropped_empty_or_corrupt": dropped_empty_mask,
        "dropped_duplicate_sha256": dropped_duplicate,
        "cohorts": df["cohort"].value_counts().to_dict() if len(df) else {},
    }
    return df, stats


def split_cxr_patient_grouped(
    df: pd.DataFrame,
    train_frac: float = 0.70,
    val_frac: float = 0.15,
    seed: int = 42,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Strictly split by patient_id (0 patient & 0 image hash overlap across Train/Val/Test)."""
    p_df = df.groupby("patient_id").agg(strat_key=("strat_key", "first")).reset_index()
    # Fall back to unstratified if any stratum has < 3 patients
    vc = p_df["strat_key"].value_counts()
    strat = p_df["strat_key"] if (vc >= 3).all() else None

    tr_p, tmp_p = train_test_split(
        p_df["patient_id"].to_numpy(),
        train_size=train_frac,
        stratify=strat,
        random_state=seed,
    )
    rel_val = val_frac / (1.0 - train_frac)
    tmp_sub = p_df.set_index("patient_id").loc[tmp_p]
    vc_tmp = tmp_sub["strat_key"].value_counts()
    strat_tmp = tmp_sub["strat_key"] if (vc_tmp >= 2).all() else None

    va_p, te_p = train_test_split(
        tmp_p,
        train_size=rel_val,
        stratify=strat_tmp,
        random_state=seed,
    )

    s_tr, s_va, s_te = set(tr_p.tolist()), set(va_p.tolist()), set(te_p.tolist())
    assert s_tr.isdisjoint(s_va) and s_tr.isdisjoint(s_te) and s_va.isdisjoint(s_te)

    df_tr = df.loc[df["patient_id"].isin(s_tr)].reset_index(drop=True)
    df_va = df.loc[df["patient_id"].isin(s_va)].reset_index(drop=True)
    df_te = df.loc[df["patient_id"].isin(s_te)].reset_index(drop=True)

    assert set(df_tr["img_sha256"]).isdisjoint(set(df_va["img_sha256"]))
    assert set(df_tr["img_sha256"]).isdisjoint(set(df_te["img_sha256"]))
    assert set(df_va["img_sha256"]).isdisjoint(set(df_te["img_sha256"]))
    return df_tr, df_va, df_te


def compute_train_eda(df_tr: pd.DataFrame, stats: Dict[str, Any]) -> Dict[str, Any]:
    """Compute EDA statistics strictly on the Training split."""
    return {
        "dataset_stats": stats,
        "train_rows": int(len(df_tr)),
        "train_patients": int(df_tr["patient_id"].nunique()),
        "train_cohorts": df_tr["cohort"].value_counts().to_dict(),
        "train_tb_prevalence": round(float(df_tr["tb_label"].mean()), 4),
        "train_mask_area_ratio_mean": round(float(df_tr["mask_area_ratio"].mean()), 4),
        "train_mask_area_ratio_std": round(float(df_tr["mask_area_ratio"].std()), 4),
    }


def generate_synthetic_cxr_dataset(out_dir: Path, n_samples: int = 36, size: int = 256, seed: int = 42) -> Path:
    """Create a deterministic synthetic Chest X-ray + bilateral lung mask folder for smoke tests."""
    rng = np.random.default_rng(seed)
    img_dir = out_dir / "CXR_png"
    msk_dir = out_dir / "masks"
    img_dir.mkdir(parents=True, exist_ok=True)
    msk_dir.mkdir(parents=True, exist_ok=True)

    yy, xx = np.mgrid[0:size, 0:size]
    for i in range(n_samples):
        cohort = "MCUCXR" if i % 2 == 0 else "CHNCXR"
        tb = 1 if i % 3 == 0 else 0
        stem = f"{cohort}_{1000 + i:04d}_{tb}"

        cx_l, cx_r = size * (0.34 + rng.uniform(-0.02, 0.02)), size * (0.66 + rng.uniform(-0.02, 0.02))
        cy = size * (0.48 + rng.uniform(-0.02, 0.02))
        rx, ry = size * 0.14, size * 0.28
        lung_l = (((xx - cx_l) / rx) ** 2 + ((yy - cy) / ry) ** 2) <= 1.0
        lung_r = (((xx - cx_r) / rx) ** 2 + ((yy - cy) / ry) ** 2) <= 1.0
        mask = np.logical_or(lung_l, lung_r)

        bg = rng.normal(150.0, 12.0, size=(size, size))
        bg[mask] = rng.normal(75.0, 10.0, size=int(mask.sum()))
        img_u8 = np.clip(bg, 0, 255).astype(np.uint8)
        msk_u8 = (mask.astype(np.uint8)) * 255

        Image.fromarray(img_u8, mode="L").save(img_dir / f"{stem}.png")
        Image.fromarray(msk_u8, mode="L").save(msk_dir / f"{stem}.png")
    return out_dir


def save_json(data: Dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(data, f, indent=2, default=str)
