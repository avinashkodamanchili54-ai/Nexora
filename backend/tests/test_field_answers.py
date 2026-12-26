"""Chat answers about the satellite may contain only what the satellite result says."""

import json
from pathlib import Path
import re

from fastapi.testclient import TestClient
import pytest

from app.main import app
from app.routers import assistant
from app.services import field_answer_service as fa
from app.services.assistant_service import assistant_service
from app.services.geospatial_service import MESSAGES

client = TestClient(app)
LANGS = ("en", "te", "hi", "ta", "kn")
ASK = {"en": "What does the satellite show for my field?", "te": "నా పొలం గురించి ఉపగ్రహం ఏమి చూపుతోంది?",
       "hi": "मेरे खेत के बारे में उपग्रह क्या दिखाता है?", "ta": "என் வயலைப் பற்றி செயற்கைக்கோள் என்ன காட்டுகிறது?",
       "kn": "ನನ್ನ ಹೊಲದ ಬಗ್ಗೆ ಉಪಗ್ರಹ ಏನು ತೋರಿಸುತ್ತದೆ?"}
FIELD = [{"lat": 18.60, "lon": 84.23}, {"lat": 18.60, "lon": 84.24}, {"lat": 18.61, "lon": 84.24}]


def good(trend="falling", view="field", recent=True):
    return {"available": True, "view": view, "acres": 2.45, "trend": trend, "recent": recent,
            "latest": {"date": "2026-12-22", "ndvi": 0.263, "ndmi": -0.031, "days_old": 47, "pixels": 63}}


def numbers(text):
    return set(re.findall(r"\d+(?:[.-]\d+)*", text))


@pytest.mark.parametrize("lang", LANGS)
@pytest.mark.parametrize("trend", ("rising", "steady", "falling", "unknown"))
@pytest.mark.parametrize("view", ("field", "area"))
@pytest.mark.parametrize("recent", (True, False))
def test_every_number_comes_from_the_result(lang, trend, view, recent):
    text = fa.describe(good(trend, view, recent), lang, "Tekkali")
    fixed = numbers(fa.TEXT[lang][trend + "Text"]) | numbers(fa.TEXT[lang]["note"])
    measured = {"22-12-2026", "0.26"} | ({"2.45"} if view == "field" else set()) | (set() if recent else {"47"})
    assert numbers(text) == measured | fixed
    assert fa.TEXT[lang][trend + "Title"] in text and "{{" not in text


@pytest.mark.parametrize("lang", LANGS)
def test_no_reading_means_no_numbers_about_the_field(lang):
    for reason in MESSAGES:
        text = fa.describe({"available": False, "reason": reason, "latest": None}, lang)
        assert text == fa.TEXT[lang]["reasons"][reason]


def test_questions_are_recognised_only_from_the_farmers_words():
    assert all(fa.is_satellite_question(q) for q in ASK.values())
    for q in ("Should I spray today?", "ఈరోజు మందు పిచికారీ చేయవచ్చా?", "Can I use green manure?",
              "[Session Weather: satellite rain estimate]\n\nFarmer Question: Can I apply urea?"):
        assert not fa.is_satellite_question(q)
    assert fa.is_satellite_question("[Session Weather: rain]\n\nFarmer Question: what is my NDVI?")


@pytest.mark.parametrize("lang", LANGS)
def test_chat_uses_the_saved_outline_and_never_the_ai_model(monkeypatch, lang):
    seen = []
    monkeypatch.setattr(assistant_service, "reply", lambda *_: pytest.fail("AI model was used"))
    monkeypatch.setattr(assistant, "_get_current_user", lambda _: {"user_id": "t"})
    monkeypatch.setattr(fa.geospatial_service, "field_health", lambda *a: seen.append(a) or good())
    r = client.post("/api/assistant/chat", json={"message": ASK[lang], "language": lang, "boundary": FIELD})
    assert r.status_code == 200 and r.json()["provider"] == "satellite-data" and "0.26" in r.json()["reply"]
    assert seen[0][2] == [(84.23, 18.60), (84.24, 18.60), (84.24, 18.61)]


def test_without_login_or_field_no_image_is_read(monkeypatch):
    monkeypatch.setattr(fa.geospatial_service, "field_health", lambda *_: pytest.fail("image was read"))
    r = client.post("/api/assistant/chat", json={"message": ASK["en"], "boundary": FIELD})
    assert r.json()["reply"] == fa.TEXT["en"]["needField"]
    monkeypatch.setattr(assistant, "_get_current_user", lambda _: {"user_id": "t"})
    r = client.post("/api/assistant/chat", json={"message": ASK["en"]})
    assert r.json()["reply"] == fa.TEXT["en"]["needField"]


def test_chat_and_screen_use_the_same_words():
    folder = Path(__file__).resolve().parents[2] / "frontend/public/locales"
    if not folder.exists():
        pytest.skip("frontend is not next to the backend")
    for lang in LANGS:
        screen = json.loads((folder / lang / "translation.json").read_text(encoding="utf-8"))["field"]
        assert {k: v for k, v in fa.TEXT[lang].items() if k in screen} == {
            k: screen[k] for k in fa.TEXT[lang] if k in screen}
        assert set(screen["reasons"]) == set(MESSAGES)


@pytest.mark.parametrize("question, fixed", [
    ("Is my crop growing well or getting weaker?", True), ("నా పంట బాగా పెరుగుతోందా", True), ("मेरी फसल कैसी है", True),
    ("What does the satellite show for my field?", True), ("Does the satellite show which disease my crop has?", True),
    ("How is the weather, and is my field still green from the satellite?", False), ("why is my crop not growing", False),
    ("which fertiliser helps my crop growth", False), ("How are my plants, they have a disease", False), ("When should I sow paddy?", False)])
def test_growth_questions_are_answered_without_the_ai(question, fixed):
    assert fa.only_about_growth(question) is fixed


def test_the_ai_may_not_explain_an_image():
    said = "Your paddy is 40 days old. The satellite shows greenness is falling. This may be a nutrient shortage."
    assert fa.before_claim(said) == "Your paddy is 40 days old."
    assert fa.before_claim("ఇప్పుడు వర్షం లేదు. పచ్చదనం తగ్గుతోంది. పోషకాల లోపం కావచ్చు.") == "ఇప్పుడు వర్షం లేదు."
    assert fa.before_claim("No rain today. Keep shallow water.") is None


def test_a_disease_question_is_told_what_the_satellite_cannot_do():
    for lang in ("en", "te", "hi", "ta", "kn"):
        assert fa.with_disease_note("which disease", "X", lang).startswith(fa.text("noDisease", lang))
    assert fa.with_disease_note("is it green", "X", "en") == "X"
