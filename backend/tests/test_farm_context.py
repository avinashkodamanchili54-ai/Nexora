"""What the AI is told about a farmer with every question."""

from datetime import datetime, timedelta, timezone

import pytest

from app.data.store import DatabaseUnavailable
from app.services import call_tools, farm_context as ctx
from app.services.farm_weather import Reading


def scan(**more):
    return {"disease_id": "blast", "disease_name": "Paddy (Rice) — Rice Blast", "crop_name": "Paddy (Rice)", "confidence": 0.95,
            "model_mode": "paddy", "quality_score": 90, "created_at": datetime.now(timezone.utc) - timedelta(days=more.pop("days", 0)), **more}


@pytest.fixture
def farmer(monkeypatch):
    box = {"scan": scan(), "looks": 0}
    field = {"field_id": "f1", "name": "A", "acreage": 0.5, "center_lat": 16.5, "center_lon": 81.9, "land": {"village": "Tenali"}, "season": {"crop": "Paddy (Rice)"}}

    def fields(user):
        box["looks"] += 1
        return box.get("fields", [field])
    monkeypatch.setattr(ctx.field_store, "list_fields", fields)
    monkeypatch.setattr(ctx.scan_store, "latest_scan", lambda user: box["scan"])
    monkeypatch.setattr(ctx.farm_weather, "readings", lambda f: [Reading(None, None, False)])
    monkeypatch.setattr(ctx.evidence_service, "climate", lambda lat, lon: {
        "days": 14, "years": 10, "recent": {"temp_c": 24, "humidity_percent": 80, "rain_mm": 4}, "usual": {"temp_c": 23, "humidity_percent": 77, "rain_mm": 14}})
    monkeypatch.setattr(ctx.field_monitor, "saved_result", lambda f: {"available": True, "recent": True, "trend": "falling", "latest": {"date": "2026-12-20"}})
    ctx._kept.clear()
    return box


def test_field_disease_climate_and_satellite_are_told(farmer):
    known = ctx.about("u1")
    for part in ("0.5 acres", "Tenali", "Rice Blast", "usual 23", "satellite reading of this field exists"):
        assert part in known.told
    assert known.photo == "Paddy (Rice) — Rice Blast" and known.acres_for() == 0.5
    ctx.about("u1")
    assert farmer["looks"] == 1          # kept for the next question
    ctx.forget("u1")
    ctx.about("u1")
    assert farmer["looks"] == 2


@pytest.mark.parametrize("last, photo, told", [
    (scan(confidence=0.4), "", "not sure"), (scan(quality_score=20), "", "not sure"), (scan(disease_id="normal"), "", "healthy"), (scan(days=20), "", None), (None, "", None)])
def test_an_unsure_or_old_photo_is_not_used_as_known(farmer, last, photo, told):
    farmer["scan"] = last
    known = ctx.about("u1")
    assert known.photo == photo and (told in known.told if told else "photo" not in known.told)


def test_two_fields_of_one_crop_are_not_guessed_between():
    known = ctx.About(farms=((1.0, ("rice",)), (3.0, ("rice",))))
    assert known.acres_for("rice") is None and known.with_said(2.0).acres_for("rice") == 2.0


def test_a_sleeping_database_or_an_unknown_caller_does_not_stop_the_answer(monkeypatch):
    ctx._kept.clear()

    def down(*_):
        raise DatabaseUnavailable("x")
    monkeypatch.setattr(ctx.field_store, "list_fields", down)
    monkeypatch.setattr(ctx, "get_user", lambda phone: None)
    assert ctx.about("u1") == ctx.about(phone="9000000001") == ctx.about() == ctx.NOTHING


def test_this_disease_is_searched_by_its_name():
    known = ctx.About(photo="Paddy (Rice) — Rice Blast")
    assert "Rice Blast" in call_tools._with_photo("how do I control this disease", known)
    assert call_tools._with_photo("how do I grow chilli", known) == "how do I grow chilli"
