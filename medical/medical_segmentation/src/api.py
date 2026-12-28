"""FastAPI Clinical Decision-Support Endpoint for 2D Chest X-Ray Lung Segmentation."""

from __future__ import annotations

import base64
import io
import json
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

os.environ.setdefault("OMP_NUM_THREADS", "1")
import numpy as np
import segmentation_models_pytorch as smp
import torch
from fastapi import FastAPI, File, UploadFile
from PIL import Image
from pydantic import BaseModel

from features_cxr import build_3ch_radiograph


class SegmentationResponse(BaseModel):
    lung_area_pct: float
    mean_confidence: float
    bounding_box_xyxy: List[int]
    image_size: List[int]
    overlay_png_base64: str
    models_loaded: bool
    prediction_timestamp: str
    clinical_disclaimer: str


class LungSegmenterService:
    def __init__(self, models_dir: Optional[Path] = None) -> None:
        base = models_dir or Path(__file__).resolve().parent.parent / "models"
        self.models_dir = base
        self.loaded = False
        self.cfg: Dict[str, Any] = {"img_size": 384, "raw_mean": 0.5, "raw_std": 0.25, "threshold_ensemble": 0.5}
        self.unet_scse = None
        self.unet_pp = None
        self._try_load()

    def _try_load(self) -> None:
        cfg_p = self.models_dir / "cxr_preproc.json"
        m1_p = self.models_dir / "smp_unet_resnet34_scse.pt"
        m2_p = self.models_dir / "smp_unetpp_resnet34.pt"
        if not (cfg_p.exists() and m1_p.exists() and m2_p.exists()):
            return
        with open(cfg_p) as f:
            self.cfg = json.load(f)

        self.unet_scse = smp.Unet(
            encoder_name="resnet34", encoder_weights=None, decoder_attention_type="scse", in_channels=3, classes=1
        )
        self.unet_scse.load_state_dict(torch.load(m1_p, map_location="cpu", weights_only=True)["state_dict"])
        self.unet_scse.eval()

        self.unet_pp = smp.UnetPlusPlus(
            encoder_name="resnet34", encoder_weights=None, in_channels=3, classes=1
        )
        self.unet_pp.load_state_dict(torch.load(m2_p, map_location="cpu", weights_only=True)["state_dict"])
        self.unet_pp.eval()
        self.loaded = True

    def segment(self, img_bytes: bytes) -> SegmentationResponse:
        img_size = int(self.cfg.get("img_size", 384))
        with Image.open(io.BytesIO(img_bytes)) as im:
            orig_rgb = im.convert("RGB")
            orig_w, orig_h = orig_rgb.size
            gray_u8 = np.asarray(im.convert("L").resize((img_size, img_size), Image.BILINEAR), dtype=np.uint8)

        if self.loaded and self.unet_scse is not None and self.unet_pp is not None:
            x_3ch = build_3ch_radiograph(
                gray_u8, float(self.cfg["raw_mean"]), float(self.cfg["raw_std"]), img_size=img_size
            )
            xt = torch.from_numpy(x_3ch[None, ...])
            with torch.no_grad():
                p1 = torch.sigmoid(self.unet_scse(xt))[0, 0].numpy()
                p2 = torch.sigmoid(self.unet_pp(xt))[0, 0].numpy()
            prob_small = 0.5 * p1 + 0.5 * p2
            thr = float(self.cfg.get("threshold_ensemble", 0.5))
        else:
            prob_small = (gray_u8 < 120).astype(np.float32) * 0.8
            thr = 0.5

        prob_full = (
            np.asarray(
                Image.fromarray((prob_small * 255.0).astype(np.uint8)).resize((orig_w, orig_h), Image.BILINEAR),
                dtype=np.float32,
            )
            / 255.0
        )
        mask = prob_full >= thr
        area_pct = round(float(mask.mean() * 100.0), 2)
        mean_conf = round(float(prob_full[mask].mean()), 4) if mask.any() else 0.0
        ys, xs = np.where(mask)
        bbox = [int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())] if len(xs) else [0, 0, 0, 0]

        # Render green anatomical overlay
        arr = np.asarray(orig_rgb, dtype=np.float32)
        overlay = arr.copy()
        overlay[mask, 0] = arr[mask, 0] * 0.55
        overlay[mask, 1] = np.clip(arr[mask, 1] * 0.55 + 115.0, 0, 255)
        overlay[mask, 2] = arr[mask, 2] * 0.55
        out_img = Image.fromarray(overlay.astype(np.uint8), mode="RGB")
        buf = io.BytesIO()
        out_img.save(buf, format="PNG")
        b64 = base64.b64encode(buf.getvalue()).decode("ascii")

        return SegmentationResponse(
            lung_area_pct=area_pct,
            mean_confidence=mean_conf,
            bounding_box_xyxy=bbox,
            image_size=[orig_w, orig_h],
            overlay_png_base64=b64,
            models_loaded=self.loaded,
            prediction_timestamp=datetime.now(timezone.utc).isoformat(),
            clinical_disclaimer="Decision support only; requires radiologist review.",
        )


app = FastAPI(title="Nexora Chest X-Ray Lung Segmentation API", version="1.0.0")
_service: Optional[LungSegmenterService] = None


def get_service() -> LungSegmenterService:
    global _service
    if _service is None:
        _service = LungSegmenterService()
    return _service


@app.get("/health")
def health() -> Dict[str, Any]:
    return {"status": "ok", "models_loaded": get_service().loaded}


@app.post("/segment_lung", response_model=SegmentationResponse)
async def segment_lung(file: UploadFile = File(...)) -> SegmentationResponse:
    content = await file.read()
    return get_service().segment(content)
