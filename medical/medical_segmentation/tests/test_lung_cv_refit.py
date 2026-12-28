"""Unit test for 2.5D Lung CT slice caching, patient-disjoint CV, and locked test split."""

from __future__ import annotations

import sys
from pathlib import Path

SRC_DIR = Path(__file__).resolve().parent.parent / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from train_3d_lung_ct import collect_lung_volumes, generate_synthetic_lung, split_lung_patients
from train_lung_cv_refit import Lung25DSliceDataset, precache_25d_lung_slices


def test_lung_25d_precache_and_cv_split(tmp_path: Path) -> None:
    tdir = generate_synthetic_lung(tmp_path / "lung25", n_vols=10, shape=(48, 48, 24))
    df = collect_lung_volumes(tdir)
    tr_df, va_df, te_df = split_lung_patients(df, seed=42)
    assert set(tr_df["patient_id"]).isdisjoint(set(te_df["patient_id"]))

    s_df, vol_paths = precache_25d_lung_slices(df, cache_dir=tmp_path / "cache25", img_size=64)
    assert len(vol_paths) == 10
    ds = Lung25DSliceDataset(s_df, is_train=True, seed=42)
    x, y = ds[0]
    assert x.shape == (3, 64, 64)
    assert y.shape == (1, 64, 64)
