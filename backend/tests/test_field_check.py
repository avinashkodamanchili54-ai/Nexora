"""The farmer is given a real answer, or told plainly why there is none. Never a guess."""
import pytest
from fastapi.testclient import TestClient

from app.main import app
from app.routers.auth import _get_current_user
from app.services import field_questions, register_service
from app.services.knowledge_store import connect
from app.config import DATA_DIR


@pytest.fixture
def client():
    app.dependency_overrides[_get_current_user] = lambda: {"user_id": "u1", "name": "Farmer", "farm_profile": {}}
    yield TestClient(app)
    app.dependency_overrides.clear()


def ask(client, **body):
    body.setdefault("crop_name", "Paddy (Rice)")
    r = client.post("/api/predict/field-check", json=body)
    assert r.status_code == 200, r.text
    return r.json()


def test_three_questions_are_asked_before_any_medicine_is_named(client):
    out = ask(client, disease_id="blast", top_candidates=[{"disease_id": "blast", "disease_name": "Blast"}])
    assert len(out["questions"]) == 3
    assert out["spray"]["options"] == [] and out["spray"]["withheld"] is True


def test_answers_that_agree_release_the_registered_medicine(client):
    out = ask(client, disease_id="blast", top_candidates=[{"disease_id": "blast", "disease_name": "Blast"}],
              answers={"blast_shape": "yes", "blast_neck": "yes"})
    assert out["verdict"] == "agrees"
    assert out["spray"]["kind"] == "registered" and out["spray"]["options"]
    one = out["spray"]["options"][0]
    assert one["product"] and one["product_dose"] and one["page"]
    assert "days before harvest" in one["waiting_days"] or "not printed" in one["waiting_days"]


def test_answers_that_contradict_the_photo_withhold_the_medicine(client):
    out = ask(client, disease_id="blast",
              top_candidates=[{"disease_id": "blast", "disease_name": "Blast"},
                              {"disease_id": "brown_spot", "disease_name": "Brown Spot"}],
              answers={"bs_sesame": "yes", "bs_ring": "yes", "blast_shape": "no"})
    assert out["verdict"] == "disagrees"
    assert out["spray"]["options"] == [] and out["ask_expert"] is True
    assert "Krishi Vigyan Kendra" in out["headline"] and "Do not spray" in out["headline"]


def test_a_virus_is_never_given_a_spray(client):
    out = ask(client, disease_id="tungro", top_candidates=[{"disease_id": "tungro", "disease_name": "Tungro"}],
              answers={"tungro_orange": "yes"})
    assert out["spray"]["kind"] == "no_cure" and out["spray"]["options"] == []
    assert "virus" in out["spray"]["note"].lower()


def test_the_other_possibilities_are_always_shown(client):
    out = ask(client, disease_id="blast",
              top_candidates=[{"disease_id": "blast", "disease_name": "Blast"},
                              {"disease_id": "brown_spot", "disease_name": "Brown Spot"},
                              {"disease_id": "hispa", "disease_name": "Hispa"}],
              answers={"blast_shape": "yes"})
    assert [o["disease_name"] for o in out["other_possibilities"]] == ["Brown Spot", "Hispa"]
    assert all(o["why_shown"] for o in out["other_possibilities"])


def test_questions_come_in_the_farmers_language(client):
    te = ask(client, disease_id="blast", language="te",
             top_candidates=[{"disease_id": "blast", "disease_name": "Blast"}])
    assert all(q["translated"] for q in te["questions"])
    assert all(any("\u0c00" <= ch <= "\u0c7f" for ch in q["question"]) for q in te["questions"])


def test_a_language_without_a_checked_translation_says_so(client):
    out = ask(client, disease_id="blast", language="ta",
              top_candidates=[{"disease_id": "blast", "disease_name": "Blast"}])
    assert all(q["translated"] is False for q in out["questions"])


def test_healthy_leaf_asks_nothing_and_offers_nothing(client):
    out = ask(client, disease_id="normal", top_candidates=[{"disease_id": "normal", "disease_name": "Healthy"}])
    assert out["questions"] == [] and out["spray"]["kind"] == "healthy" and out["spray"]["options"] == []


def test_every_dose_shown_comes_from_the_register_and_names_its_page():
    conn = connect(DATA_DIR / "knowledge.db")
    try:
        seen = 0
        for disease_id in register_service.TARGETS:
            for s in register_service.sprays_for(conn, disease_id):
                seen += 1
                assert s.product_dose or s.ai_dose, f"{disease_id}: {s.product} has no dose"
                assert s.page > 0
                row = conn.execute(
                    "SELECT reliable FROM pesticide_uses WHERE product = ? AND reliable = 1 LIMIT 1", (s.product,)
                ).fetchone()
                assert row, f"{s.product} is not a reliable register row"
        assert seen > 20
    finally:
        conn.close()


def test_restricted_products_are_never_offered():
    from app.services.knowledge_terms import restricted_in
    conn = connect(DATA_DIR / "knowledge.db")
    try:
        for disease_id in register_service.TARGETS:
            for s in register_service.sprays_for(conn, disease_id):
                assert not restricted_in(s.product), f"{s.product} is restricted"
    finally:
        conn.close()


def test_no_question_confirms_two_diseases_at_once():
    """A question both candidates answer yes to decides nothing, so it must not exist."""
    for disease_id, questions in field_questions.QUESTIONS.items():
        assert len(questions) == 3, disease_id
        assert all(q.points_to == disease_id for q in questions), disease_id
        assert len({q.key for q in questions}) == 3
    keys = [q.key for qs in field_questions.QUESTIONS.values() for q in qs]
    assert len(keys) == len(set(keys)), "two diseases share a question key, so answers would leak between them"
