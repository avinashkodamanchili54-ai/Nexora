"""Unit and smoke tests for Paddy Doctor v3 training pipeline."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

TRAINING_DIR = Path(__file__).resolve().parents[1] / "training"
if str(TRAINING_DIR) not in sys.path:
    sys.path.insert(0, str(TRAINING_DIR))

from train_paddy_doctor_v3 import (
    DEFAULT_PADDY_CLASSES,
    build_classifier_head,
    parse_args,
    stratified_split,
    train_and_evaluate,
)


def test_stratified_split_zero_overlap() -> None:
    paths = [f"/tmp/cls_{c}/img_{i}.jpg" for c in range(10) for i in range(20)]
    labels = [c for c in range(10) for _ in range(20)]
    (tr_p, tr_y), (va_p, va_y), (te_p, te_y) = stratified_split(paths, labels, seed=42)

    assert len(tr_p) == 140
    assert len(va_p) == 30
    assert len(te_p) == 30
    assert set(tr_p).isdisjoint(va_p)
    assert set(tr_p).isdisjoint(te_p)
    assert set(va_p).isdisjoint(te_p)
    assert len(set(tr_y)) == 10 and len(set(va_y)) == 10 and len(set(te_y)) == 10


@pytest.mark.parametrize("dense_layers", [0, 1, 2])
def test_build_classifier_head_depths(dense_layers: int) -> None:
    import torch

    head = build_classifier_head(768, len(DEFAULT_PADDY_CLASSES), dense_layers)
    head.eval()
    out = head(torch.randn(4, 768))
    assert out.shape == (4, 10)


def test_synthetic_smoke_pipeline(tmp_path: Path) -> None:
    args = parse_args([
        "--synthetic-smoke",
        "--no-pretrained",
        "--output-dir", str(tmp_path / "out"),
        "--img-size", "64",
        "--batch-size", "8",
        "--head-search-epochs", "2",
        "--warmup-epochs", "1",
        "--finetune-epochs", "1",
    ])
    summary = train_and_evaluate(args)
    assert summary["selected_dense_layers"] in {0, 1, 2}
    assert summary["selected_lr"] in {0.1, 0.01}
    assert len(summary["search_history"]) == 6
    assert (tmp_path / "out" / "paddy_doctor_v3_best.pt").exists()
    assert (tmp_path / "out" / "paddy_doctor_v3_metrics.json").exists()
