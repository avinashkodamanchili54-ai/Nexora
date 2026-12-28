"""Unit tests for Stage 4 Abdominal CT Segmentation (HU windowing, caching, zero-leakage splits)."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

SRC_DIR = Path(__file__).resolve().parent.parent / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from train_abdominal_ct import (
    Abdominal25DSliceDataset,
    collect_abdominal_volumes,
    compute_dev_only_eda,
    generate_synthetic_abdominal,
    precache_25d_abdominal_slices,
    split_abdominal_patients,
    window_abdominal_ct,
)


def test_window_abdominal_ct_bounds() -> None:
    arr = np.array([[[-500.0, -150.0, 50.0, 250.0, 1000.0]]], dtype=np.float32)
    out = window_abdominal_ct(arr)
    assert np.allclose(out[0, 0], [-1.0, -1.0, 0.0, 1.0, 1.0], atol=1e-5)
    assert out.dtype == np.float32


def test_abdominal_split_eda_and_precache(tmp_path: Path) -> None:
    tdir = generate_synthetic_abdominal(tmp_path / "abd_raw", n_vols=10, shape=(48, 48, 24), seed=42)
    df = collect_abdominal_volumes(tdir)
    assert len(df) == 10

    dev_df, te_df = split_abdominal_patients(df, test_size=0.20, seed=42)
    assert set(dev_df["patient_id"]).isdisjoint(set(te_df["patient_id"]))

    eda = compute_dev_only_eda(dev_df, n_locked_test=len(te_df))
    assert eda["n_dev_patients"] == len(dev_df)
    assert eda["n_locked_test_patients"] == len(te_df)
    assert 0.0 < eda["fg_voxel_ratio"] < 0.25

    s_df, vol_paths = precache_25d_abdominal_slices(
        df, cache_dir=tmp_path / "abd_cache", img_size=64, organ_sample_ratio=0.80, seed=42
    )
    assert len(vol_paths) == 10
    fg_frac = float(s_df["has_fg"].mean())
    assert fg_frac >= 0.65

    ds = Abdominal25DSliceDataset(s_df, is_train=True, seed=42)
    x, y = ds[0]
    assert x.shape == (3, 64, 64)
    assert y.shape == (1, 64, 64)


def test_collect_lits_layout(tmp_path: Path) -> None:
    (tmp_path / "volume_pt1").mkdir(parents=True)
    (tmp_path / "segmentations").mkdir(parents=True)
    for vid in ("0", "12"):
        (tmp_path / "volume_pt1" / f"volume-{vid}.nii").write_bytes(b"")
        (tmp_path / "segmentations" / f"segmentation-{vid}.nii").write_bytes(b"")
    df = collect_abdominal_volumes(tmp_path)
    assert len(df) == 2
    assert set(df["patient_id"]) == {"lits_0", "lits_12"}
