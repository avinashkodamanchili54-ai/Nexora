"""Automated tests for 3D BraTS patient-split, 4-channel MRI normalization, and 3D models."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch

SRC_DIR = Path(__file__).resolve().parent.parent / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from train_3d_brats import (
    BraTS3DPatchDataset,
    collect_brats_volumes,
    generate_synthetic_brats,
    split_brats_patients,
)


def test_brats_3d_split_and_patch_loader(tmp_path: Path) -> None:
    tdir = generate_synthetic_brats(tmp_path / "brats", n_vols=10, shape=(48, 48, 48))
    df = collect_brats_volumes(tdir)
    assert len(df) == 10
    tr_df, va_df, te_df = split_brats_patients(df, seed=42)
    assert set(tr_df["patient_id"]).isdisjoint(set(va_df["patient_id"]))
    assert set(tr_df["patient_id"]).isdisjoint(set(te_df["patient_id"]))
    assert set(va_df["patient_id"]).isdisjoint(set(te_df["patient_id"]))

    ds = BraTS3DPatchDataset(tr_df, patch_size=(32, 32, 32), is_train=True, seed=42)
    x, y = ds[0]
    assert x.shape == (4, 32, 32, 32)
    assert y.shape == (3, 32, 32, 32)
    assert torch.isfinite(x).all()
