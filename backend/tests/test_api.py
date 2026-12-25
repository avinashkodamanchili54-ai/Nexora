import io
from fastapi.testclient import TestClient
from PIL import Image, ImageDraw
import pytest

from app.main import app
from app.services.image_quality_service import InvalidImageError, image_quality_service
from app.services.ml_service import ml_service

from tests.conftest import needs_db

client = TestClient(app)


def _img_bytes(color, size=(224, 224), spots=False) -> bytes:
    img = Image.new("RGB", size, color=color)
    if spots:
        draw = ImageDraw.Draw(img)
        # High-contrast leaf vein & lesion details so image is sharp & textured
        for x in range(20, size[0] - 20, 28):
            draw.line((x, 10, x + 15, size[1] - 10), fill=(30, 110, 30), width=3)
            draw.ellipse((x, 80, x + 14, 96), fill=(150, 80, 20))
        # Per-pixel grain. A real photo of a leaf carries detail in every pixel, and
        # without it this fixture is smooth enough to be refused as out of focus, which
        # would make the quality tests pass for the wrong reason.
        img = _grain(img)
    buf = io.BytesIO()
    img.save(buf, format="JPEG")
    return buf.getvalue()


def _grain(img: Image.Image, amount: int = 26, seed: int = 7) -> Image.Image:
    """Add fine noise, keeping each pixel's colour balance so foliage detection is unchanged."""
    import numpy as np

    rng = np.random.default_rng(seed)
    a = np.asarray(img, dtype=np.int16)
    a += rng.integers(-amount, amount, size=a.shape, dtype=np.int16)
    return Image.fromarray(np.clip(a, 0, 255).astype("uint8"))


# --- 1. ImageQualityService.assess() unit tests ---

def test_image_quality_sharp_leaf():
    report = image_quality_service.assess(_img_bytes((50, 140, 40), spots=True))
    assert report.is_leaf_likely is True
    assert report.is_blurry is False
    assert report.is_dark is False
    assert report.is_usable is True
    assert report.quality_score >= 90


def test_image_quality_blurry_uniform():
    report = image_quality_service.assess(_img_bytes((50, 140, 40), spots=False))
    assert report.is_blurry is True
    assert report.is_leaf_likely is True
    assert report.quality_score < 100


def test_image_quality_dark_and_low_res():
    report = image_quality_service.assess(_img_bytes((8, 12, 8), size=(80, 80)))
    assert report.is_dark is True
    assert report.is_usable is False
    assert len(report.warnings) >= 2


def test_image_quality_non_leaf_blue_wall():
    report = image_quality_service.assess(_img_bytes((20, 40, 210), spots=False))
    assert report.is_leaf_likely is False
    assert report.is_usable is False


def test_image_quality_corrupted_bytes():
    with pytest.raises(InvalidImageError):
        image_quality_service.assess(b"not-valid-image-bytes")


def test_lesion_heatmap_generation():
    data_url = image_quality_service.generate_lesion_heatmap_b64(_img_bytes((50, 140, 40), spots=True))
    assert data_url.startswith("data:image/png;base64,")
    assert len(data_url) > 200


# --- 2. End-to-End API & Edge-Case Tests ---

def test_health_and_models_status():
    res = client.get("/health")
    assert res.status_code == 200
    assert res.json()["service"] == "krishi-sakhi-ai"

    m = client.get("/api/models/status")
    assert m.status_code == 200
    assert {item["key"] for item in m.json()["models"]} == {"plantvillage", "paddy_doctor"}


@needs_db
def test_weather_spray_windows_and_validation():
    res = client.get("/api/weather/alerts?location=Guntur&lat=16.3067&lon=80.4365")
    assert res.status_code == 200
    body = res.json()
    if body["available"]:  # live service; offline behaviour is covered in test_weather_honesty.py
        assert len(body["spray_windows"]) == 5
    else:
        assert body["temperature_c"] is None

    bad = client.get("/api/weather/alerts?lat=999")
    assert bad.status_code == 422
    assert bad.json()["error"]["code"] == "VALIDATION_ERROR"

    out = client.post(
        "/api/weather/outbreaks",
        json={
            "location": "Tenali",
            "crop": "Paddy (Rice)",
            "symptom_summary": "Spindle spots on leaves",
            "severity": "High",
        },
    )
    assert out.status_code == 200
    assert out.json()["location"] == "Tenali"


def test_predict_corrupted_image_returns_400(signed_in):
    res = client.post(
        "/api/predict",
        files={"image": ("bad.jpg", b"corrupt-data", "image/jpeg")},
        data={"language": "en", "crop_mode": "paddy"},
    )
    assert res.status_code == 400
    assert res.json()["error"]["code"] == "BAD_REQUEST"


@needs_db
def test_multiframe_smart_scan_picks_best_frame(monkeypatch, signed_in):
    """Frame choice, quality scoring and the heatmap, with a model standing in.

    This test used to pass with no model at all, because predict_disease then invented a
    disease from the image hash. It is about which frame the scanner picks, not about the
    classifier, so the classifier is stubbed here rather than faked inside the app.
    """
    monkeypatch.setattr(ml_service, "predict_disease",
                        lambda *a, **k: ("brown_spot", 0.91, "stub-model-for-test"))
    monkeypatch.setattr(ml_service, "predict_disease_top_k",
                        lambda *a, **k: [("brown_spot", 0.91), ("blast", 0.06)])
    dark_blur = _img_bytes((10, 12, 10), size=(90, 90))
    sharp_leaf = _img_bytes((55, 145, 45), size=(256, 256), spots=True)

    res = client.post(
        "/api/predict",
        files=[
            ("images", ("blurry.jpg", dark_blur, "image/jpeg")),
            ("images", ("sharp.jpg", sharp_leaf, "image/jpeg")),
        ],
        data={"language": "te", "crop_mode": "paddy"},
    )
    assert res.status_code == 200
    body = res.json()
    assert body["frames_evaluated"] == 2
    assert max(body["frame_scores"]) == body["image_quality"]["quality_score"]
    assert body["heatmap_data_url"].startswith("data:image/png;base64,")
    assert body["guidance"]["do_not_do"]


def test_rootcause_refine_rescores_hypotheses():
    yes_res = client.post(
        "/api/investigate/refine",
        json={
            "scan_id": "test1234",
            "disease_id": "bacterial_leaf_blight",
            "confidence": 0.75,
            "language": "en",
            "humidity_percent": 82,
            "answers": {"morning_ooze": "Yes", "heavy_urea": "Yes", "insects_seen": "No"},
        },
    )
    no_res = client.post(
        "/api/investigate/refine",
        json={
            "scan_id": "test1234",
            "disease_id": "bacterial_leaf_blight",
            "confidence": 0.75,
            "language": "en",
            "humidity_percent": 82,
            "answers": {"morning_ooze": "No", "insects_seen": "Yes"},
        },
    )
    assert yes_res.status_code == 200
    assert no_res.status_code == 200
    yes_top = yes_res.json()["hypotheses"][0]["likelihood"]
    no_disease = next(h["likelihood"] for h in no_res.json()["hypotheses"] if h["category"] == "Disease")
    assert yes_top > no_disease


def test_regional_resources_and_diseases():
    for loc, expected in [
        ("Guntur", "Andhra Pradesh"),
        ("Warangal", "Telangana"),
        ("Thanjavur", "Tamil Nadu"),
        ("Mandya", "Karnataka"),
    ]:
        r = client.get(f"/api/diseases/resources/regional?location={loc}")
        assert r.status_code == 200
        assert r.json()["region"] == expected
        assert "1800-180-1551" in r.json()["helpline_number"]


def test_assistant_and_voice_endpoints():
    chat = client.post(
        "/api/assistant/chat",
        json={
            "message": "Should I spray fungicide today?",
            "language": "te",
            "crop": "Paddy (Rice)",
            "growth_stage": "Vegetative / Tillering",
            "location": "Guntur",
        },
    )
    assert chat.status_code == 200
    assert chat.json()["language"] == "te"
    assert chat.json()["reply"]

    tts_ok = client.post("/api/voice/tts", json={"text": "నమస్కారం", "language": "te"})
    assert tts_ok.status_code == 200
    assert tts_ok.headers["content-type"] == "audio/mpeg"

    tts_bad = client.post("/api/voice/tts", json={"text": "Bonjour", "language": "fr"})
    assert tts_bad.status_code == 422
    assert tts_bad.json()["error"]["code"] == "VALIDATION_ERROR"


@needs_db
def test_farmer_and_history_lifecycle(signed_in):
    reg = client.post(
        "/api/farmers/register",
        json={
            "name": "Ramesh",
            "phone": "9876543210",
            "preferred_language": "te",
            "location": "Guntur",
            "crop": "Paddy (Rice)",
            "variety": "BPT 5204",
            "acreage": 3.2,
            "sowing_date": "2026-10-15",
            "center_lat": 16.3067,
            "center_lon": 80.4365,
            "boundary_coords": [
                {"lat": 16.306, "lon": 80.436},
                {"lat": 16.307, "lon": 80.436},
                {"lat": 16.307, "lon": 80.437},
            ],
        },
    )
    assert reg.status_code == 200
    fid = reg.json()["farmer_id"]
    assert client.get(f"/api/farmers/{fid}").status_code == 200
    assert client.get("/api/farmers/nonexistent-id").status_code == 404


def test_supabase_auth_flow(_rolled_back_database):
    """Register, log in, read /me, update the profile.

    The account is created by the test and rolled back afterwards. It used to log in as a sample
    user that was expected to already exist in the database, which tied the test to one particular
    Supabase project and failed everywhere else.
    """
    if _rolled_back_database is None:
        pytest.skip("no database reachable")
    signup = client.post("/api/auth/register", json={
        "phone": "9876543210", "password": "password123", "name": "Ramesh Naidu",
        "preferred_language": "te", "crop_type": "Paddy (Rice)", "crop_mode": "paddy",
    })
    assert signup.status_code in (201, 409), signup.text

    res = client.post(
        "/api/auth/login",
        json={"phone": "9876543210", "password": "password123"},
    )
    assert res.status_code == 200, res.text
    data = res.json()
    assert "token" in data
    assert data["user"]["phone"] == "9876543210"
    assert "Ramesh Naidu" in data["user"]["name"]
    token = data["token"]

    # Verify /me endpoint
    me_res = client.get(
        "/api/auth/me",
        headers={"Authorization": f"Bearer {token}"},
    )
    assert me_res.status_code == 200
    assert me_res.json()["phone"] == "9876543210"

    # Update profile
    up_res = client.put(
        "/api/auth/update-profile",
        headers={"Authorization": f"Bearer {token}"},
        json={"name": "Ramesh Naidu Updated", "preferred_language": "te"},
    )
    assert up_res.status_code == 200
    assert up_res.json()["name"] == "Ramesh Naidu Updated"


def test_alerts_endpoint():
    res = client.get("/api/alerts?crop=Paddy (Rice)&growth_stage=Tillering")
    assert res.status_code == 200
    data = res.json()
    assert "alerts" in data
    assert "count" in data
