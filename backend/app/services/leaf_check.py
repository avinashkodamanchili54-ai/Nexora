"""Is this a photo of a crop leaf? Asked before any disease model sees the photo.

The colour check only counts green and brown, so a green bottle passed as a leaf and was given a disease name,
and a real leaf on a plain background was turned away. This looks at what is in the photo: a small general image
model (MobileNetV3) with one layer trained on leaves against everyday objects. See docs/CAPTURE_GATE.md.
"""
import io
import logging
import threading
from typing import Optional

from PIL import Image

from app.config import LEAF_LIMIT, MODELS_DIR
from app.models.schemas import ImageQualityReport

log = logging.getLogger(__name__)
PATH = MODELS_DIR / "leaf_check" / "leaf_check.pt"
_lock = threading.Lock()
_model = None   # None: not loaded yet. False: could not be loaded.


def _load():
    global _model
    with _lock:
        if _model is None:
            try:
                import torch
                from torchvision import models as tv_models

                saved = torch.load(PATH, map_location="cpu", weights_only=True)
                net = tv_models.mobilenet_v3_small(weights=None).features
                net.load_state_dict(saved["features"])
                _model = (net.eval(), saved["weights"], saved["bias"])
            except Exception as exc:
                log.warning("leaf check not loaded, only the colour check is used: %s", exc)
                _model = False
    return _model


def leaf_score(image_bytes: bytes) -> Optional[float]:
    """0 to 1, higher is more like a crop leaf. None when the check is not available."""
    model = _load()
    if not model:
        return None
    import numpy as np
    import torch

    net, weights, bias = model
    img = Image.open(io.BytesIO(image_bytes))
    img.draft("RGB", (448, 448))   # reads a large phone photo faster
    rgb = torch.from_numpy(np.asarray(img.convert("RGB").resize((224, 224), Image.BILINEAR), dtype="float32") / 255)
    rgb = (rgb - torch.tensor([0.485, 0.456, 0.406])) / torch.tensor([0.229, 0.224, 0.225])
    with torch.no_grad():
        seen = net(rgb.permute(2, 0, 1)[None]).mean((2, 3))[0]
        return float(torch.sigmoid(seen @ weights + bias))


def judge(image_bytes: bytes, report: ImageQualityReport, paddy: bool) -> ImageQualityReport:
    """The photo report with the leaf check added.

    Paddy keeps the colour check as well: its model was wrong on all 8 test photos that check refused.
    For other crops the colour check is dropped, because it refused 99 of 215 real leaf photos.
    """
    if report.block_reason in ("too_small", "blurry"):
        return report
    score = leaf_score(image_bytes)
    if score is None:
        return report
    if score < LEAF_LIMIT:
        return report.model_copy(update={
            "block_reason": "not_leaf", "is_leaf_likely": False, "is_usable": False,
            "quality_score": min(report.quality_score, 40)})
    if report.block_reason == "not_crop" and not paddy:
        quality = min(100, report.quality_score + 35)   # what the colour check had taken off
        return report.model_copy(update={
            "block_reason": None, "is_leaf_likely": True, "quality_score": quality, "is_usable": quality >= 45,
            "warnings": [w for w in report.warnings if "foliage" not in w]})
    return report
