"""Unit tests for Unified Zero-Leakage ACDC + M&Ms Cardiac MRI Pipeline."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

SRC_DIR = Path(__file__).resolve().parent.parent / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from train_cardiac_acdc import generate_synthetic_acdc
from train_cardiac_combined import CombinedCardiac25DDataset, precache_combined_frames, split_combined_patients
from train_mnms_multivendor import generate_synthetic_mnms


def test_combined_acdc_mnms_zero_leakage(tmp_path: Path) -> None:
    acdc_dir = generate_synthetic_acdc(tmp_path / "acdc", n_patients=8, shape=(64, 64, 8), seed=42)
    mnms_dir = generate_synthetic_mnms(tmp_path / "mnms", n_patients=8, shape=(64, 64, 8, 6), seed=43)

    patients_df, slices_df, frame_meta = precache_combined_frames(
        acdc_dir, mnms_dir, cache_dir=tmp_path / "comb_cache", img_size=64
    )
    assert set(patients_df["dataset"]) == {"ACDC", "MNMS"}
    assert len(patients_df) == 16  # 8 ACDC + 8 M&Ms globally unique patient keys
    assert len(frame_meta) == 32   # 16 patients x 2 ED/ES frames

    dev_df, te_df = split_combined_patients(patients_df, seed=42)
    assert set(dev_df["patient_key"]).isdisjoint(set(te_df["patient_key"]))
    # Both datasets represented in both Dev and Locked Test
    assert set(dev_df["dataset"]) == {"ACDC", "MNMS"}
    assert set(te_df["dataset"]) == {"ACDC", "MNMS"}

    ds = CombinedCardiac25DDataset(slices_df, is_train=True, seed=42)
    x, y = ds[0]
    assert x.shape == (3, 64, 64)
    assert y.shape == (1, 64, 64)
    assert set(np.unique(y.numpy()).tolist()).issubset({0, 1, 2, 3})
