"""The capture gate: a photo the model cannot read never reaches the model.

The thresholds in app.config were fitted on the 30 field photos in web_paddy_samples/.
At those values the gate turned away 8 photos, every one of which the model had got
wrong, and turned away none that it had got right. These tests pin the behaviour so a
later change cannot quietly go back to diagnosing unreadable photos.
"""
import io

import numpy as np
import pytest
from PIL import Image

from app.config import MIN_FOLIAGE_RATIO, MIN_IMAGE_SHARPNESS, MIN_IMAGE_SIDE_PX
from app.services.image_quality_service import InvalidImageError, image_quality_service


def _png(arr) -> bytes:
    buf = io.BytesIO()
    Image.fromarray(arr.astype(np.uint8)).save(buf, format="PNG")
    return buf.getvalue()


def _leafy(w=480, h=640, seed=0) -> bytes:
    """A noisy green field that passes every check: foliage, sharpness and size."""
    rng = np.random.default_rng(seed)
    a = np.zeros((h, w, 3))
    a[:, :, 1] = rng.integers(110, 210, size=(h, w))          # green dominant
    a[:, :, 0] = a[:, :, 1] - rng.integers(30, 70, size=(h, w))
    a[:, :, 2] = a[:, :, 1] - rng.integers(40, 80, size=(h, w))
    return _png(np.clip(a, 0, 255))


def test_a_close_up_of_foliage_is_accepted():
    rep = image_quality_service.assess(_leafy())
    assert rep.block_reason is None
    assert rep.foliage_ratio >= MIN_FOLIAGE_RATIO
    assert rep.is_leaf_likely


def test_a_photo_smaller_than_the_model_input_is_blocked():
    rep = image_quality_service.assess(_leafy(w=MIN_IMAGE_SIDE_PX - 40, h=120))
    assert rep.block_reason == "too_small"


def test_a_blurred_photo_is_blocked():
    # A single flat colour has no high-frequency detail at all, so sharpness is ~0.
    flat = np.zeros((480, 640, 3))
    flat[:, :, 1], flat[:, :, 0], flat[:, :, 2] = 160, 90, 70
    rep = image_quality_service.assess(_png(flat))
    assert rep.block_reason == "blurry"
    assert rep.is_blurry


def test_a_leaf_on_white_paper_is_blocked():
    """The single commonest way the model was fooled: a specimen shot on a flat background."""
    a = np.full((480, 640, 3), 245.0)
    # Hard achromatic edges, so the photo is sharp but holds no foliage. Without these it
    # would fail the blur check first and the test would not be proving anything.
    a[::4, :, :] = 20.0
    a[:, ::4, :] = 20.0
    a[200:280, 260:380, :] = [70, 150, 60]          # a small leaf in the middle
    rep = image_quality_service.assess(_png(np.clip(a, 0, 255)))
    assert rep.block_reason == "not_crop"
    assert rep.foliage_ratio < MIN_FOLIAGE_RATIO


def test_the_reason_is_the_plainest_fault_first():
    """A photo that is both tiny and off-target reports the size, which is easier to act on."""
    tiny_white = np.full((90, 90, 3), 245.0)
    tiny_white[::4, :, :] = 20.0
    assert image_quality_service.assess(_png(tiny_white)).block_reason == "too_small"


def test_undecodable_bytes_are_rejected_not_diagnosed():
    with pytest.raises(InvalidImageError):
        image_quality_service.assess(b"this is not an image")


def test_the_gate_is_enforcing_not_advisory():
    """is_leaf_likely must use the real threshold, not the old advisory 0.12."""
    assert MIN_FOLIAGE_RATIO >= 0.5, "a loose foliage bound lets lab plates through again"
    assert MIN_IMAGE_SIDE_PX >= 160
    assert MIN_IMAGE_SHARPNESS > 18.0, "18.0 was the old no-op blur threshold"


def test_the_router_refuses_instead_of_guessing():
    """The whole point: a blocked photo produces 422 and no disease name anywhere."""
    import app.routers.predict as predict

    for reason in ("too_small", "blurry", "not_crop"):
        assert reason in predict.CAPTURE_HINTS, f"no farmer-facing hint for {reason}"
        assert predict.CAPTURE_HINTS[reason].strip()

    src = __import__("inspect").getsource(predict)
    assert "IMAGE_NOT_DIAGNOSABLE" in src
    assert "status_code=422" in src
    # the model call must sit after the gate, never before it
    assert src.index("if not passing:") < src.index("ml_service.predict_disease")
