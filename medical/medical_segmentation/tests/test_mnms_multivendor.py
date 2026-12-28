"""Unit tests for M&Ms Multi-Vendor Cardiac MRI Segmentation."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

SRC_DIR = Path(__file__).resolve().parent.parent / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from train_mnms_multivendor import (
    MNMS25DSliceDataset,
    canonicalize_cardiac_labels,
    collect_mnms_scans,
    generate_synthetic_mnms,
    precache_mnms_25d_slices,
    split_mnms_patients,
)


def test_mnms_label_canonicalization_matches_acdc() -> None:
    raw = np.array([0, 1, 2, 3], dtype=np.uint8)  # M&Ms: 1=LV, 2=MYO, 3=RV
    canon = canonicalize_cardiac_labels(raw, label_order="mnms")
    assert canon.tolist() == [0, 3, 2, 1]  # Canonical ACDC: 1=RV, 2=MYO, 3=LV


def test_mnms_4d_extraction_split_and_precache(tmp_path: Path) -> None:
    root = generate_synthetic_mnms(tmp_path / "mnms_raw", n_patients=12, shape=(64, 64, 10, 6), seed=42)
    df = collect_mnms_scans(root)
    assert len(df) == 12
    assert set(df["vendor"]).issubset({"A", "B", "C", "D"})

    dev_df, te_df = split_mnms_patients(df, seed=42)
    assert set(dev_df["patient_id"]).isdisjoint(set(te_df["patient_id"]))

    s_df, frame_meta = precache_mnms_25d_slices(df, cache_dir=tmp_path / "mnms_cache", img_size=64, label_order="mnms")
    assert len(frame_meta) == 24  # 12 patients x 2 annotated ED/ES frames
    ds = MNMS25DSliceDataset(s_df, is_train=True, seed=42)
    x, y = ds[0]
    assert x.shape == (3, 64, 64)
    assert y.shape == (1, 64, 64)
    assert set(np.unique(y.numpy()).tolist()).issubset({0, 1, 2, 3})
