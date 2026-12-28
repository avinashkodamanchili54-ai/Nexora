"""Unit tests for 3-Class Liver & Liver Tumour CT Segmentation."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

SRC_DIR = Path(__file__).resolve().parent.parent / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from train_liver_tumor_ct import (
    Liver25DSliceDataset,
    collect_lits_volumes,
    compute_liver_dev_eda,
    generate_synthetic_liver_tumor,
    precache_liver_25d_slices,
    split_liver_patients,
    window_liver_ct,
)


def test_window_liver_ct_bounds() -> None:
    arr = np.array([[[-400.0, -150.0, 50.0, 250.0, 900.0]]], dtype=np.float32)
    out = window_liver_ct(arr)
    assert np.allclose(out[0, 0], [-1.0, -1.0, 0.0, 1.0, 1.0], atol=1e-5)


def test_liver_3class_split_eda_and_precache(tmp_path: Path) -> None:
    tdir = generate_synthetic_liver_tumor(tmp_path / "lits_raw", n_vols=10, shape=(48, 48, 24), seed=42)
    df = collect_lits_volumes(tdir, source_tag="lits")
    assert len(df) == 10

    dev_df, te_df = split_liver_patients(df, test_size=0.20, seed=42)
    assert set(dev_df["patient_id"]).isdisjoint(set(te_df["patient_id"]))

    eda = compute_liver_dev_eda(dev_df, n_locked_test=len(te_df))
    assert eda["n_dev_patients"] == len(dev_df)
    assert eda["n_locked_test_patients"] == len(te_df)
    assert eda["liver_voxel_ratio"] > 0.0
    assert eda["tumour_voxel_ratio"] > 0.0

    s_df, vol_paths = precache_liver_25d_slices(
        df, cache_dir=tmp_path / "lits_cache", img_size=64, tumour_sample_ratio=0.75, seed=42
    )
    assert len(vol_paths) == 10
    assert float(s_df["has_tumour"].mean()) >= 0.55

    ds = Liver25DSliceDataset(s_df, is_train=True, seed=42)
    x, y = ds[0]
    assert x.shape == (3, 64, 64)
    assert y.shape == (1, 64, 64)
    uniq = set(np.unique(y.numpy()).tolist())
    assert uniq.issubset({0, 1, 2})
