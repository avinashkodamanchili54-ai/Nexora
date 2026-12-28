"""Unit tests for Kaggle TPU Liver-ROI Tumour pipeline (zero PyTorch/SMP dependencies)."""

from __future__ import annotations

import ast
import sys
from pathlib import Path

import numpy as np

SRC_DIR = Path(__file__).resolve().parent.parent / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from train_liver_tumor_tpu import (
    collect_all_lits_volumes,
    compute_liver_bbox,
    generate_synthetic_lits_tpu,
    precache_liver_roi_volumes,
    remove_tiny_components_3d,
    split_patients_zero_leakage,
    window_hu,
)


def test_tpu_script_syntax_and_helpers(tmp_path: Path) -> None:
    src_file = SRC_DIR / "train_liver_tumor_tpu.py"
    ast.parse(src_file.read_text())

    w = window_hu(np.array([0.0, 75.0, 150.0], dtype=np.float32), 0.0, 150.0)
    assert np.allclose(w, [-1.0, 0.0, 1.0], atol=1e-5)

    mask = np.zeros((16, 16, 8), dtype=bool)
    mask[0:2, 0:2, 0] = True
    mask[6:11, 6:11, 2:5] = True
    assert remove_tiny_components_3d(mask, min_voxels=25).sum() == 75

    root = generate_synthetic_lits_tpu(tmp_path / "lits_tpu", n_vols=8, shape=(96, 96, 20), seed=42)
    df = collect_all_lits_volumes([root])
    assert len(df) == 8

    _, vol_paths, eda = precache_liver_roi_volumes(df, cache_dir=tmp_path / "tpu_cache", img_size=128, seed=42)
    assert len(vol_paths) == 8 and eda["total_tumour_slices"] > 0

    dev_p, te_p = split_patients_zero_leakage(list(vol_paths.keys()), test_size=0.25, seed=42)
    assert set(dev_p).isdisjoint(set(te_p))
    assert compute_liver_bbox(np.zeros((16, 16, 4), dtype=np.uint8)) is None
