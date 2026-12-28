"""Unit tests for Stage 6 KiTS19 3-Class Kidney & Tumour CT Segmentation."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

SRC_DIR = Path(__file__).resolve().parent.parent / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from train_kidney_kits19 import (
    KiTS1925DSliceDataset,
    collect_kits19_cases,
    ensure_hwd_orientation,
    generate_synthetic_kits19,
    precache_kits19_25d,
)


def test_kits19_orientation_and_precache(tmp_path: Path) -> None:
    v = np.zeros((16, 64, 64), dtype=np.float32)
    l = np.zeros((16, 64, 64), dtype=np.uint8)
    v_hwd, l_hwd = ensure_hwd_orientation(v, l)
    assert v_hwd.shape == (64, 64, 16) and l_hwd.shape == (64, 64, 16)

    root = generate_synthetic_kits19(tmp_path / "kits19_syn", n_cases=6, shape=(16, 64, 64), seed=42)
    df = collect_kits19_cases(root)
    assert len(df) == 6

    s_df, vol_paths, eda = precache_kits19_25d(df, cache_dir=tmp_path / "kits19_cache", img_size=96, seed=42)
    assert len(vol_paths) == 6 and eda["tumour_slices"] > 0

    ds = KiTS1925DSliceDataset(s_df, is_train=True, seed=42)
    x, y = ds[0]
    assert x.shape == (3, 96, 96)
    assert y.shape == (1, 96, 96)
    assert set(np.unique(y.numpy()).tolist()).issubset({0, 1, 2})
