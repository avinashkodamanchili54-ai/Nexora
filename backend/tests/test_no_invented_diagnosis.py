"""A missing model must produce a refusal, never a diagnosis.

`ml_service.predict_disease` used to end with a "deterministic local fallback": it took the
SHA-256 of the photo, picked a disease with the first byte and set the confidence from the
second, landing between 85% and 98%. The app reported "0/2 Models" in a live run, so that was
the path a real farmer hit. A farmer cannot tell an invented diagnosis from a real one, and may
buy and spray on the strength of it.

These tests exist so that path cannot come back quietly.
"""
import inspect
import io
import re

import pytest
from fastapi.testclient import TestClient
from PIL import Image, ImageDraw

from app.main import app
from app.services import ml_service as ml_module
from app.services.ml_service import ModelUnavailableError, ml_service

from tests.conftest import needs_db

client = TestClient(app)


def _leaf(color=(55, 145, 45), size=(256, 256)) -> bytes:
    img = Image.new("RGB", size, color=color)
    draw = ImageDraw.Draw(img)
    for x in range(20, size[0] - 20, 28):
        draw.line((x, 10, x + 15, size[1] - 10), fill=(30, 110, 30), width=3)
        draw.ellipse((x, 80, x + 14, 96), fill=(150, 80, 20))
    # Fine grain, so this fixture passes the capture gate and the test exercises what it
    # is about - what happens when no model is loaded - rather than being refused first.
    import numpy as np

    rng = np.random.default_rng(7)
    a = np.asarray(img, dtype=np.int16) + rng.integers(-26, 26, size=(size[1], size[0], 3), dtype=np.int16)
    img = Image.fromarray(np.clip(a, 0, 255).astype("uint8"))
    buf = io.BytesIO()
    img.save(buf, format="JPEG")
    return buf.getvalue()


@pytest.fixture
def no_models(monkeypatch):
    """A server with no weights loaded at all, which is what the live app was running as."""
    monkeypatch.setattr(ml_service, "models", {})
    return ml_service


# --- the service refuses ---

def test_predict_raises_instead_of_guessing(no_models):
    with pytest.raises(ModelUnavailableError):
        no_models.predict_disease(_leaf(), crop_mode="paddy", crop_name="Paddy (Rice)")


def test_top_k_raises_instead_of_guessing(no_models):
    with pytest.raises(ModelUnavailableError):
        no_models.predict_disease_top_k(_leaf(), crop_mode="paddy", crop_name="Paddy (Rice)")


def test_the_general_crop_path_refuses_too(no_models):
    """The other-crops model had the same fallback, reachable with a different crop_mode."""
    with pytest.raises(ModelUnavailableError):
        no_models.predict_disease(_leaf(), crop_mode="general", crop_name="Tomato")


def test_the_refusal_says_why_and_promises_nothing(no_models):
    with pytest.raises(ModelUnavailableError) as e:
        no_models.predict_disease(_leaf(), crop_mode="paddy", crop_name="Paddy (Rice)")
    msg = str(e.value).lower()
    assert "not loaded" in msg
    assert "not being guessed" in msg or "no diagnosis" in msg
    # a refusal must not read like a result
    for word in ("blight", "blast", "brown_spot", "confidence"):
        assert word not in msg, f"the refusal mentions {word!r}"


# --- the endpoint refuses, and leaves no trace ---

def test_endpoint_returns_503_not_a_disease(no_models, signed_in):
    res = client.post(
        "/api/predict",
        files=[("images", ("leaf.jpg", _leaf(), "image/jpeg"))],
        data={"language": "te", "crop_mode": "paddy", "crop_name": "Paddy (Rice)"},
    )
    assert res.status_code == 503, res.status_code
    body = res.json()
    assert "disease_name" not in body and "confidence" not in body, body
    # the app shapes errors as {"error": {"code", "message"}}; accept a plain detail too
    msg = (body.get("error") or {}).get("message") or body.get("detail") or ""
    assert "not loaded" in msg.lower(), body
    assert (body.get("error") or {}).get("code") == "SERVICE_UNAVAILABLE", body


def test_a_refused_scan_is_not_written_to_history(no_models, signed_in):
    """A guessed diagnosis used to be saved, so it came back in the farmer's scan history."""
    before = client.get("/api/history").json()
    client.post(
        "/api/predict",
        files=[("images", ("leaf.jpg", _leaf(), "image/jpeg"))],
        data={"language": "te", "crop_mode": "paddy", "crop_name": "Paddy (Rice)"},
    )
    after = client.get("/api/history").json()
    assert after == before, "a refused scan changed the history"


@needs_db
def test_a_loaded_model_still_answers(no_models, monkeypatch, signed_in):
    """The guard must only fire when there is no model. Otherwise it would break the real path."""
    monkeypatch.setattr(ml_service, "predict_disease",
                        lambda *a, **k: ("brown_spot", 0.88, "stub-model-for-test"))
    monkeypatch.setattr(ml_service, "predict_disease_top_k",
                        lambda *a, **k: [("brown_spot", 0.88)])
    res = client.post(
        "/api/predict",
        files=[("images", ("leaf.jpg", _leaf(), "image/jpeg"))],
        data={"language": "en", "crop_mode": "paddy", "crop_name": "Paddy (Rice)"},
    )
    assert res.status_code == 200, res.text
    assert res.json()["confidence"] == pytest.approx(0.88)


# --- the source itself ---

def test_no_image_hash_decides_a_diagnosis():
    """Grep the module, so a fallback cannot be reintroduced under another name."""
    src = inspect.getsource(ml_module)
    assert "hashlib" not in src, "ml_service imports a hash library again"
    for pattern in (r"sha256", r"md5", r"digest\(\)"):
        assert not re.search(pattern, src), f"ml_service mentions {pattern} again"


def test_no_hard_coded_confidence_is_returned():
    """0.85 was the floor of the invented confidence band, and the top_k stand-in value."""
    src = inspect.getsource(ml_module)
    returns = [ln.strip() for ln in src.splitlines() if ln.strip().startswith("return")]
    for ln in returns:
        assert not re.search(r"\b0\.(8[0-9]|9[0-9])\b", ln), f"a fixed confidence is returned: {ln}"


# --- the ensemble's own refusal, added after the first fix missed it ---

def test_ensemble_refuses_when_both_sub_models_fail(monkeypatch):
    """One model loaded but broken at predict time used to yield a flat 10% guess.

    predict_disease enters its model branch when a paddy entry merely exists in self.models.
    If the Keras model is absent and the PyTorch path then throws -- a missing torchvision at
    predict time, say -- both probability vectors are None. That case returned
    np.ones(10)/10, whose argmax is index 0: bacterial_leaf_blight at 10% confidence.
    """
    class Boom:
        def __call__(self, *a, **k):
            raise RuntimeError("torchvision is gone")

    monkeypatch.setattr(ml_service, "models", {"paddy_doctor_pt": Boom()})
    from PIL import Image as PILImage
    with pytest.raises(ModelUnavailableError):
        ml_service._predict_paddy_ensemble(PILImage.new("RGB", (256, 256), (55, 145, 45)))


def test_no_uniform_distribution_is_returned():
    src = inspect.getsource(ml_module)
    assert "np.ones(len(paddy_classes))" not in src, "the flat-distribution guess is back"


def test_the_healthy_class_is_not_suppressed():
    """A guard here multiplied the healthy class by 0.3, so it could only ever move a healthy
    field toward a disease verdict. A wrong disease verdict costs a farmer money on spray."""
    src = inspect.getsource(ml_module)
    assert "*= 0.3" not in src, "the anti-false-healthy guard is back"
    assert "norm_idx" not in src, "the healthy class is being singled out again"
