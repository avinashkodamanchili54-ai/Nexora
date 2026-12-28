"""Automated tests for CXR lung segmentation leakage guards, 3-ch features, HD95, and FastAPI."""

from __future__ import annotations

import io
import sys
from pathlib import Path

import numpy as np
from fastapi.testclient import TestClient
from PIL import Image

SRC_DIR = Path(__file__).resolve().parent.parent / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from api import app
from dataset_cxr import (
    collect_cxr_pairs,
    generate_synthetic_cxr_dataset,
    split_cxr_patient_grouped,
)
from features_cxr import TrainCXRIntensityScaler, build_3ch_radiograph
from metrics_seg import compute_hd95, compute_seg_metrics


def test_patient_split_and_sha256_dedup(tmp_path: Path) -> None:
    ds_dir = generate_synthetic_cxr_dataset(tmp_path / "cxr", n_samples=24, size=128)
    # Create an exact duplicate image to verify SHA256 deduplication
    first_img = sorted((ds_dir / "CXR_png").glob("*.png"))[0]
    first_msk = sorted((ds_dir / "masks").glob("*.png"))[0]
    Image.open(first_img).save(ds_dir / "CXR_png" / "MCUCXR_9999_0.png")
    Image.open(first_msk).save(ds_dir / "masks" / "MCUCXR_9999_0.png")

    df, stats = collect_cxr_pairs(ds_dir)
    assert stats["dropped_duplicate_sha256"] == 1
    df_tr, df_va, df_te = split_cxr_patient_grouped(df, seed=42)
    assert set(df_tr["patient_id"]).isdisjoint(set(df_va["patient_id"]))
    assert set(df_tr["patient_id"]).isdisjoint(set(df_te["patient_id"]))
    assert set(df_va["patient_id"]).isdisjoint(set(df_te["patient_id"]))
    assert set(df_tr["img_sha256"]).isdisjoint(set(df_te["img_sha256"]))


def test_3ch_features_and_metrics(tmp_path: Path) -> None:
    ds_dir = generate_synthetic_cxr_dataset(tmp_path / "cxr2", n_samples=8, size=128)
    df, _ = collect_cxr_pairs(ds_dir)
    scaler = TrainCXRIntensityScaler().fit(df["image_path"].tolist(), img_size=128)
    gray = np.asarray(Image.open(df["image_path"].iloc[0]).convert("L"), dtype=np.uint8)
    x3 = build_3ch_radiograph(gray, scaler.mean_, scaler.std_, img_size=128)
    assert x3.shape == (3, 128, 128)
    assert np.isfinite(x3).all()

    gt = np.zeros((64, 64), dtype=bool)
    gt[16:48, 16:48] = True
    m = compute_seg_metrics(gt, gt)
    assert m["dice"] == 1.0 and m["iou"] == 1.0 and compute_hd95(gt, gt) == 0.0


def test_fastapi_segment_lung_contract() -> None:
    client = TestClient(app)
    assert client.get("/health").status_code == 200
    img = Image.fromarray(np.full((128, 128), 90, dtype=np.uint8), mode="L")
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    resp = client.post("/segment_lung", files={"file": ("test.png", buf.getvalue(), "image/png")})
    assert resp.status_code == 200
    body = resp.json()
    assert 0.0 <= body["lung_area_pct"] <= 100.0
    assert len(body["bounding_box_xyxy"]) == 4
    assert len(body["overlay_png_base64"]) > 50
