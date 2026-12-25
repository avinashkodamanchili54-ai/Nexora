"""One photo, one farm, one answer: the right farm, no medicine on a doubt, and nothing taken from another farmer."""
import uuid
from datetime import datetime, timezone

import pytest

from app.data import field_store, scan_store, user_store
from app.services import agent_tools, one_check, photo_result, photo_talk
from tests.conftest import needs_db

BLAST = [{"disease_id": "blast", "disease_name": "Rice Blast", "confidence": 0.9},
         {"disease_id": "brown_spot", "disease_name": "Brown Spot", "confidence": 0.08}]


def scan(**over):
    return {"scan_id": "s1", "field_id": None, "disease_id": "blast", "disease_name": "Paddy (Rice) — Rice Blast", "crop_name": "Paddy (Rice)",
            "confidence": 0.95, "model_mode": "", "quality_score": 90, "top_candidates": BLAST, "answers": {}, "verdict": "",
            "created_at": datetime.now(timezone.utc), **over}


def farm(key, crop="Paddy (Rice)", acres=1.0):
    return {"field_id": key, "name": key, "acreage": acres, "season": {"crop": crop}, "land": {}, "district": "", "center_lat": None, "center_lon": None}


@pytest.fixture
def box(monkeypatch):
    box = {"scan": scan(), "farms": [farm("a", acres=0.5)], "saved": []}
    monkeypatch.setattr(scan_store, "get_scan", lambda sid, uid: dict(box["scan"]) if sid == "s1" else None)
    monkeypatch.setattr(scan_store, "latest_scan", lambda uid: dict(box["scan"]))
    monkeypatch.setattr(scan_store, "save_check", lambda *a, **k: box["saved"].append(k))
    monkeypatch.setattr(field_store, "list_fields", lambda uid: box["farms"])
    monkeypatch.setattr(one_check.field_monitor, "saved_result", lambda f: None)
    return box


def test_the_farm_is_never_guessed():
    assert one_check.farm_for(scan(), [farm("a")])["field_id"] == "a"
    assert one_check.farm_for(scan(), [farm("a"), farm("b", "Tomato")])["field_id"] == "a"
    assert one_check.farm_for(scan(), [farm("a"), farm("b")]) is None
    assert one_check.farm_for(scan(), [farm("b", "Tomato")]) is None, "a paddy leaf is not from the tomato farm"
    assert one_check.farm_for(scan(field_id="b"), [farm("a"), farm("b")])["field_id"] == "b"


def test_two_farms_are_offered_and_no_amount_is_worked_out(box):
    box["farms"] = [farm("a", acres=0.5), farm("b", acres=3)]
    out = one_check.run("u", "s1")
    assert out["farm"] is None and len(out["farms"]) == 2 and "0.5 acres" not in out["medicine"]
    chosen = one_check.run("u", "s1", field_id="a")
    assert chosen["farm"]["acres"] == 0.5 and "0.5 acres" in chosen["medicine"]
    assert box["saved"][-1]["field_id"] == "a"


def test_answers_that_fit_keep_the_result_and_are_saved(box):
    out = one_check.run("u", "s1", answers={"blast_shape": "yes", "made_up": "yes", "blast_neck": "maybe"})
    assert out["status"] == "agrees" and out["answers"] == {"blast_shape": "yes"} and out["medicine"]
    assert box["saved"] == [{"field_id": "a", "answers": {"blast_shape": "yes"}, "verdict": "agrees"}]


def test_a_doubt_gives_no_medicine_and_offers_an_expert(box):
    out = one_check.run("u", "s1", answers={"blast_shape": "no", "bs_sesame": "yes"})
    assert out["status"] == "doubt" and out["points_to"] == "Brown Spot"
    assert out["medicine"] == "" and out["ask_expert"] and out["kvk"]["call_centre"]


def test_no_to_every_sign_points_to_no_other_disease(box):
    for candidates in (BLAST, BLAST[:1], []):
        box["scan"] = scan(top_candidates=candidates)
        out = one_check.run("u", "s1", answers={"blast_shape": "no", "blast_neck": "no", "bs_sesame": "no"})
        assert out["status"] == "doubt" and out["points_to"] == ""


def test_not_sure_changes_nothing(box):
    out = one_check.run("u", "s1", answers={"blast_shape": "not_sure"})
    assert out["status"] == "likely" and out["medicine"]


def test_answers_cannot_make_an_unclear_photo_sure(box):
    box["scan"] = scan(confidence=0.3)
    out = one_check.run("u", "s1", answers={"blast_shape": "yes", "blast_neck": "yes"})
    assert out["status"] == "unsure" and out["medicine"] == "" and out["ask_expert"]


def test_a_healthy_leaf_has_no_questions_and_no_medicine(box):
    box["scan"] = scan(disease_id="normal", disease_name="Healthy", top_candidates=[])
    out = one_check.run("u", "s1")
    assert out["status"] == "healthy" and not out["questions"] and not out["medicine"] and not out["ask_expert"]


def test_an_unlikely_second_guess_is_not_asked_about(box):
    assert [q["key"] for q in one_check.questions(scan(), "en")] == ["blast_shape", "blast_neck", "bs_sesame"]
    assert len(one_check.questions(scan(top_candidates=[BLAST[0], {**BLAST[1], "confidence": 0.01}]), "te")) == 2


def test_another_farmers_scan_or_farm_is_refused(box):
    for wrong in ({"scan_id": "other"}, {"scan_id": "s1", "field_id": "other"}):
        with pytest.raises(one_check.NotFound):
            one_check.run("u", **wrong)


def test_a_doubted_photo_is_not_sure_anywhere():
    assert photo_result.is_sure(scan()) and not photo_result.is_sure(scan(verdict="disagrees"))


def test_the_questions_are_asked_one_at_a_time_and_a_doubt_holds_the_medicine(box):
    state, said = photo_talk.begin("u", "en")
    assert "Rice Blast" in said and "grain of rice" in said and "black or brown" not in said and not box["saved"]
    state, said = photo_talk.heard(state, "u", "No, they are not that shape", "en")
    state, said = photo_talk.heard(state, "u", "no", "en")
    state, said = photo_talk.heard(state, "u", "Yes, round like sesame seeds", "en")
    assert photo_talk.heard(state, "u", "So which medicine should I spray?", "en") == (state, said), "the AI must not guess another disease here"
    assert photo_talk.heard(state, "u", "which medicine for stem borer in rice", "en") == (None, "")
    assert photo_talk.heard(state, "u", "how is the weather", "en") == (None, "")
    assert "does not fit Rice Blast" in said and "1800-180-1551" in said and " ml " not in said
    assert box["saved"][-1]["verdict"] == "disagrees"


def test_when_it_fits_the_medicine_for_their_acres_follows(box):
    state, _ = photo_talk.begin("u", "te")
    for answer in ("అవును, అలాగే ఉన్నాయి", "అవును", "కాదు"):
        state, said = photo_talk.heard(state, "u", answer, "te")
    assert state is None and "సరిపోతోంది" in said and "0.5" in said


def test_an_unclear_answer_is_asked_once_more_and_a_new_question_ends_the_check(box):
    state, _ = photo_talk.begin("u", "en")
    again, said = photo_talk.heard(state, "u", "hmm the leaf", "en")
    assert again["missed"] and "yes, no or do not know" in said
    assert photo_talk.heard(again, "u", "hmm the leaf", "en") == (None, "")
    assert photo_talk.heard(state, "u", "how much urea should I put for my paddy field now", "en") == (None, "")
    assert not box["saved"]


@pytest.mark.parametrize("text, meaning", [
    ("yes", "yes"), ("no", "no"), ("I do not know", "not_sure"), ("తెలియదు", "not_sure"), ("లేదు", "no"), ("మచ్చలు లేవు", "no"),
    ("ఉన్నాయి", "yes"), ("हाँ", "yes"), ("नहीं", "no"), ("पता नहीं", "not_sure"), ("தெரியாது", "not_sure"), ("ಇಲ್ಲ", "no"), ("the weather", None)])
def test_answers_are_read_in_every_language(text, meaning):
    assert photo_talk.understood(text) == meaning


@pytest.mark.parametrize("text, starts", [
    ("Is my last photo result really correct?", True), ("నా ఫోటో ఫలితం నిజమేనా", True), ("मेरी फोटो का नतीजा सही है क्या", True),
    ("take a photo of my leaf", False), ("what is the right time to sow", False), ("ఫోటో తీయాలి", False)])
def test_when_the_check_starts(text, starts):
    assert photo_talk.wants(text) is starts


def test_a_question_not_written_in_this_language_is_not_asked(box):
    state, said = photo_talk.begin("u", "hi")
    assert state is None and "जैसा दिखता है" in said


@pytest.mark.parametrize("channel", ["web", "phone"])
def test_both_agents_can_start_it(box, channel):
    assert "check_last_photo" in [t.name for t in agent_tools.for_channel(channel)]
    assert agent_tools._check_last_photo(agent_tools.Context(user_id="u"), {})["photo_check"]["left"]


@needs_db
def test_in_the_real_tables():
    from app.data.store import database
    ids = []
    with database() as run:
        for n in range(2):
            ids.append(f"check-{uuid.uuid4().hex[:8]}")
            run("INSERT INTO public.users (user_id, name, phone, email, password_hash, created_at) VALUES (%s, 'T', %s, %s, 'x', 0)", ids[n], f"9{uuid.uuid4().int % 10**9:09d}", f"{ids[n]}@example.com")
        run("INSERT INTO public.fields (field_id, user_id, name) VALUES ('fa', %s, 'A'), ('fb', %s, 'B')", ids[0], ids[0])
    sid = scan_store.add_scan(ids[0], disease_id="blast", disease_name="Rice Blast", confidence=.9, top_candidates=BLAST)
    scan_store.save_check(sid, ids[0], field_id="fa", conditions={"weather": {"temp_c": 22}})
    scan_store.save_check(sid, ids[0], answers={"blast_shape": "yes"}, verdict="agrees")
    scan_store.save_check(sid, ids[1], verdict="disagrees")   # another farmer
    found = scan_store.get_scan(sid, ids[0])
    assert (found["field_id"], found["answers"], found["verdict"]) == ("fa", {"blast_shape": "yes"}, "agrees")
    assert found["top_candidates"] == BLAST and scan_store.get_scan(sid, ids[1]) is None

    def kept():
        with database() as run:
            return run("SELECT conditions FROM public.scans WHERE scan_id = %s", sid)[0]["conditions"]
    assert kept() == {"weather": {"temp_c": 22}}
    scan_store.save_check(sid, ids[0], field_id="fb")
    assert kept() is None, "the other farm's weather must not stay"
    scan_store.save_check(sid, ids[0], field_id="fa", conditions={"late": 1})
    assert kept() is None and scan_store.get_scan(sid, ids[0])["field_id"] == "fb", "a late look must not undo the farmer's choice"
