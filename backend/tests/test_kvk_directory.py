"""The directory must cover the country, and must never invent a centre or a phone number."""
import json
import re

import pytest
from fastapi.testclient import TestClient

from app.config import BASE_DIR
from app.main import app
from app.routers.auth import _get_current_user
from app.services import kvk_service

DIRECTORY = json.loads((BASE_DIR / "app" / "data" / "kvk" / "kvk_directory.json").read_text())


@pytest.fixture
def client():
    app.dependency_overrides[_get_current_user] = lambda: {
        "user_id": "u1", "name": "Farmer", "farm_profile": {"location": "Guntur"}}
    yield TestClient(app)
    app.dependency_overrides.clear()


def test_every_centre_has_a_state_a_district_and_an_address():
    assert len(DIRECTORY) > 700
    for row in DIRECTORY:
        assert row["state"] and row["district"] and row["address"], row
        assert row["pin"] == "" or re.fullmatch(r"\d{6}", row["pin"]), row


def test_the_whole_country_is_covered():
    states = {r["state"] for r in DIRECTORY}
    assert len(states) >= 33
    # The big farming states a farmer is most likely to be in
    for state in ("Andhra Pradesh", "Telangana", "Karnataka", "Tamil Nadu", "Punjab",
                  "Uttar Pradesh", "Maharashtra", "West Bengal", "Bihar", "Madhya Pradesh"):
        assert state in states, state
    assert len({(r["state"], r["district"]) for r in DIRECTORY}) > 600


def test_andhra_pradesh_is_covered_district_by_district():
    """Andhra Pradesh is the first state this app serves, so its districts are checked by name."""
    ap = {r["district"] for r in DIRECTORY if r["state"] == "Andhra Pradesh"}
    for district in ("Guntur", "Krishna", "West Godavari", "East Godavari", "Chittoor",
                     "Anantapur", "Kurnool", "Nellore", "Prakasam", "Srikakulam",
                     "Visakhapatnam", "Vizianagaram", "Kadapa"):
        assert district in ap, district


@pytest.mark.parametrize("place,state,district", [
    ("Guntur", "Andhra Pradesh", "Guntur"),
    ("Karnal", "Haryana", "Karnal"),
    ("Raichur", "Karnataka", "Raichur"),
    ("Nalgonda", "Telangana", "Nalgonda"),
    ("Thanjavur", "Tamil Nadu", "Thanjavur"),
    ("Ludhiana", "Punjab", "Ludhiana"),
])
def test_a_district_finds_its_own_centre(place, state, district):
    out = kvk_service.advice_for(place, state)
    assert out["centres"], place
    assert out["centres"][0]["district"] == district
    assert out["centres"][0]["match"] == "district"


def test_an_unknown_district_is_not_passed_off_as_the_farmers_own():
    out = kvk_service.advice_for("Nowhere At All", "Kerala")
    assert out["centres"]
    assert all(c["match"] != "district" for c in out["centres"])
    assert "nearest in your state" in out["note"]


def test_a_postcode_brings_the_closer_centres_first():
    out = kvk_service.centres_for("", "Andhra Pradesh", "522001")   # Guntur postcode
    assert out[0]["district"] == "Guntur"
    assert out[0]["match"] == "same_state_nearby_postcode"


def test_the_kisan_call_centre_number_is_always_offered():
    for place, state in [("Guntur", "Andhra Pradesh"), ("", ""), ("Nowhere", "Kerala")]:
        out = kvk_service.advice_for(place, state)
        assert out["call_centre"]["number"] == "1800-180-1551"
        assert out["call_centre"]["name"] == "Kisan Call Centre"


def test_no_centre_claims_a_phone_number_we_do_not_have():
    """ICAR's public tables have no telephone numbers. Inventing one would send a farmer nowhere."""
    for row in DIRECTORY:
        assert "phone" not in row and "number" not in row
        assert not re.search(r"\b[6-9]\d{9}\b", row["address"]), row["address"]


def test_the_endpoint_answers_for_the_farmers_saved_district(client):
    out = client.get("/api/kvk/near").json()
    assert out["centres"][0]["district"] == "Guntur"
    assert out["call_centre"]["number"] == "1800-180-1551"


def test_the_scan_result_names_the_farmers_own_kvk(client):
    out = client.post("/api/predict/field-check", json={
        "disease_id": "blast", "crop_name": "Paddy (Rice)",
        "top_candidates": [{"disease_id": "blast", "disease_name": "Blast"}],
        "answers": {"blast_shape": "yes"},
    }).json()
    assert out["kvk"]["centres"][0]["district"] == "Guntur"
    assert out["kvk"]["call_centre"]["number"] == "1800-180-1551"
