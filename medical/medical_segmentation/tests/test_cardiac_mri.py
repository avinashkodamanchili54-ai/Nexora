"""Unit tests for Stage 5 Cardiac MRI Left Atrium Segmentation (Task02_Heart)."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

SRC_DIR = Path(__file__).resolve().parent.parent / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from train_cardiac_mri import (
    Cardiac25DSliceDataset,
    collect_cardiac_volumes,
    compute_cardiac_dev_eda,
    generate_synthetic_cardiac,
    normalize_cardiac_mri,
    precache_cardiac_25d_slices,
    split_cardiac_patients,
)


def test_normalize_cardiac_mri_bounds() -> None:
    arr = np.array([[[0.0, 50.0, 100.0, 150.0, 500.0]]], dtype=np.float32)
    out = normalize_cardiac_mri(arr)
    assert out[0, 0, 0] == 0.0
    assert float(out.min()) >= -1.0 and float(out.max()) <= 1.0


def test_cardiac_split_eda_and_precache(tmp_path: Path) -> None:
    tdir = generate_synthetic_cardiac(tmp_path / "heart_raw", n_vols=10, shape=(48, 48, 24), seed=42)
    df = collect_cardiac_volumes(tdir)
    assert len(df) == 10

    dev_df, te_df = split_cardiac_patients(df, test_size=0.20, seed=42)
    assert set(dev_df["patient_id"]).isdisjoint(set(te_df["patient_id"]))

    eda = compute_cardiac_dev_eda(dev_df, n_locked_test=len(te_df))
    assert eda["n_dev_patients"] == len(dev_df)
    assert eda["n_locked_test_patients"] == len(te_df)
    assert eda["fg_voxel_ratio"] > 0.0

    s_df, vol_paths = precache_cardiac_25d_slices(df, cache_dir=tmp_path / "heart_cache", img_size=64, seed=42)
    assert len(vol_paths) == 10
    ds = Cardiac25DSliceDataset(s_df, is_train=True, seed=42)
    x, y = ds[0]
    assert x.shape == (3, 64, 64)
    assert y.shape == (1, 64, 64)
