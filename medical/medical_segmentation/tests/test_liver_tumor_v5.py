"""Unit tests for Stage 4 v5 High-Resolution Liver-ROI Tumour Cascade."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

SRC_DIR = Path(__file__).resolve().parent.parent / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from train_liver_tumor_v5 import (
    LiverTumourROISliceDataset,
    collect_all_lits_volumes,
    generate_synthetic_lits_v5,
    precache_liver_roi_volumes,
    remove_tiny_components_3d,
    window_hu,
)


def test_multi_window_and_cc_cleanup() -> None:
    arr = np.array([0.0, 75.0, 150.0, 300.0], dtype=np.float32)
    w = window_hu(arr, 0.0, 150.0)
    assert np.allclose(w, [-1.0, 0.0, 1.0, 1.0], atol=1e-5)

    mask = np.zeros((20, 20, 10), dtype=bool)
    mask[0:2, 0:2, 0] = True  # 4 voxels -> removed
    mask[8:13, 8:13, 3:5] = True  # 50 voxels -> kept
    cleaned = remove_tiny_components_3d(mask, min_voxels=25)
    assert cleaned.sum() == 50


def test_lits_v5_roi_precache_and_dataset(tmp_path: Path) -> None:
    root = generate_synthetic_lits_v5(tmp_path / "lits_v5", n_vols=8, shape=(96, 96, 20), seed=42)
    df = collect_all_lits_volumes([root])
    assert len(df) == 8

    s_df, vol_paths, eda = precache_liver_roi_volumes(df, cache_dir=tmp_path / "roi_cache", img_size=128, seed=42)
    assert len(vol_paths) == 8
    assert eda["total_tumour_slices"] > 0

    ds = LiverTumourROISliceDataset(s_df, is_train=True, seed=42)
    x, y = ds[0]
    assert x.shape == (3, 128, 128)
    assert y.shape == (1, 128, 128)
    assert set(np.unique(y.numpy()).tolist()).issubset({0.0, 1.0})
