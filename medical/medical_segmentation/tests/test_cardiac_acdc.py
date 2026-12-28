"""Unit tests for 4-Class Multi-Chamber Cardiac MRI Segmentation (ACDC MICCAI'17)."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

SRC_DIR = Path(__file__).resolve().parent.parent / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from train_cardiac_acdc import (
    ACDC25DSliceDataset,
    collect_acdc_frames,
    compute_acdc_dev_eda,
    generate_synthetic_acdc,
    normalize_acdc_mri,
    precache_acdc_25d_slices,
    split_acdc_patients,
)


def test_normalize_acdc_bounds() -> None:
    arr = np.array([[[0.0, 40.0, 80.0, 160.0, 400.0]]], dtype=np.float32)
    out = normalize_acdc_mri(arr)
    assert out[0, 0, 0] == 0.0
    assert float(out.min()) >= -1.0 and float(out.max()) <= 1.0


def test_acdc_4class_patient_split_and_precache(tmp_path: Path) -> None:
    tdir = generate_synthetic_acdc(tmp_path / "acdc_raw", n_patients=12, shape=(64, 64, 10), seed=42)
    df = collect_acdc_frames(tdir)
    assert len(df) == 24  # 12 patients x 2 frames (ED/ES)

    dev_df, te_df = split_acdc_patients(df, seed=42)
    assert set(dev_df["patient_id"]).isdisjoint(set(te_df["patient_id"]))

    eda = compute_acdc_dev_eda(dev_df, n_test_patients=int(te_df["patient_id"].nunique()))
    assert eda["rv_voxel_ratio"] > 0.0 and eda["myo_voxel_ratio"] > 0.0 and eda["lv_voxel_ratio"] > 0.0

    s_df, frame_paths = precache_acdc_25d_slices(df, cache_dir=tmp_path / "acdc_cache", img_size=64)
    assert len(frame_paths) == 24
    ds = ACDC25DSliceDataset(s_df, is_train=True, seed=42)
    x, y = ds[0]
    assert x.shape == (3, 64, 64)
    assert y.shape == (1, 64, 64)
    assert set(np.unique(y.numpy()).tolist()).issubset({0, 1, 2, 3})
