"""Automated tests for 3D Lung CT HU windowing, /tmp pre-caching, and patient split."""

from __future__ import annotations

import sys
from pathlib import Path

import torch

SRC_DIR = Path(__file__).resolve().parent.parent / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from train_3d_lung_ct import (
    LungCT3DCachedDataset,
    collect_lung_volumes,
    generate_synthetic_lung,
    precache_lung_volumes,
    split_lung_patients,
)


def test_lung_3d_precache_and_split(tmp_path: Path) -> None:
    tdir = generate_synthetic_lung(tmp_path / "lung", n_vols=10, shape=(48, 48, 48))
    df = collect_lung_volumes(tdir)
    cached = precache_lung_volumes(df, cache_dir=tmp_path / "cache")
    tr_df, va_df, te_df = split_lung_patients(cached, seed=42)
    assert set(tr_df["patient_id"]).isdisjoint(set(va_df["patient_id"]))
    assert set(tr_df["patient_id"]).isdisjoint(set(te_df["patient_id"]))
    assert set(va_df["patient_id"]).isdisjoint(set(te_df["patient_id"]))

    ds = LungCT3DCachedDataset(tr_df, patch_size=(32, 32, 32), is_train=True, seed=42)
    x, y = ds[0]
    assert x.shape == (1, 32, 32, 32)
    assert y.shape == (1, 32, 32, 32)
    assert x.min() >= -1.01 and x.max() <= 1.01
