"""Search and dose checks on a tiny database with made-up vectors. No model is loaded."""

import numpy as np
import pytest

from app.models.schemas import AssistantChatRequest
from app.services import assistant_service as assistant
from app.services import knowledge_service as ks
from app.services.knowledge_terms import CROP_NAMES, pest_keys, restricted_in
from app.services.knowledge_store import sync


def _chunk(collection, section, crops, text, restricted=(), use=None):
    return {"collection": collection, "title": collection.title(), "section": section, "crops": crops, "page_start": 4,
            "page_end": 4, "text": text, "restricted": list(restricted), "use": use}


def _use(product, reliable, target="Fruit rot"):
    return {"category": "fungicide", "product": product, "crop": "x", "target": target, "ai_dose": "", "product_dose": "2000 gm",
            "water": "", "waiting_days": "8", "instructions": "", "page": 4, "reliable": reliable}


def write_db(path, chunks, model=ks.MODEL_NAME, made=None):
    """Every passage points the same way, so `_near(0.9)` is a question that is 0.9 similar to all of them."""
    def embed(batch):
        if made is not None:
            made.extend(chunks[at]["text"] for at in batch)
        return np.tile(np.array([1, 0], dtype="float32"), (len(batch), 1))
    return sync(path, chunks, [], model, embed, 2)


def _near(similarity):
    return lambda _: np.array([similarity, (1 - similarity**2) ** 0.5], dtype="float32")


CHUNKS = [
    _chunk("register", "Captan 75% WP", ["chilli"], "Captan on chilli for fruit rot. Product dose: 2000 gm", use=_use("Captan", True)),
    _chunk("register", "Other", ["rice"], "Other on rice for blast. Product dose: 300 ml", use=_use("Other", True, "Blast")),
    _chunk("register", "Unread", ["chilli"], "Unread on chilli. The dose could not be read", use=_use("Unread", False)),
    _chunk("kcc", "chilli fruit rot", ["chilli"], "Remove rotten fruits and spray mancozeb 3 gm"),
    _chunk("kcc", "chilli old", ["chilli"], "Spray monocrotophos 2 ml", restricted=["monocrotophos"]),
    _chunk("kcc", "Test call", [], "Thanking you for calling"),
    _chunk("guide", "Neemastra", [], "Neemastra needs 5 kg neem leaves"),
    _chunk("guide", "Black gram", ["black gram", "rice"], "Sow black gram after rice"),
]


@pytest.fixture
def service(tmp_path, monkeypatch):
    write_db(tmp_path / "k.db", CHUNKS)
    monkeypatch.setattr(ks.embedding_service, "query", _near(0.9))
    return ks.KnowledgeService(tmp_path / "k.db")


def test_only_usable_passages_for_the_right_crop(service):
    found = {h.section for h in service.search("fruit rot, what should I spray", crop="Chilli")}
    assert found == {"Captan 75% WP", "chilli fruit rot", "Neemastra"}


def test_crop_in_the_question_wins_over_the_profile(service):
    assert "Other" in {h.section for h in service.search("blast in paddy", crop="Chilli")}


def test_nothing_close_gives_nothing(service, monkeypatch):
    monkeypatch.setattr(ks.embedding_service, "query", _near(0.5))
    assert service.search("who won the match", crop="Chilli") == []


@pytest.mark.parametrize("question", ["who won the match", "thrips", "కలుపు మందు", "organic control of fruit rot"])
def test_no_pesticide_without_the_right_pest(service, question):
    assert not [h for h in service.search(question, crop="Chilli") if h.collection == "register"]


@pytest.mark.parametrize("question, pest", [
    ("వరిలో అగ్గి తెగులు మందు", "blast"), ("సుడిదోమ", "brown plant hopper"), ("మిర్చిలో తామర పురుగులు", "thrips"),
    ("तना छेदक", "stem borer"), ("सफेद मक्खी", "whitefly"), ("பிண்டி", None), ("పిండినల్లి", "mealybug"),
    ("white backed plant hopper", None), ("இலைப்பேன்", "thrips"),
])
def test_local_pest_names(question, pest):
    assert pest_keys(question) == ([pest] if pest else [])


@pytest.mark.parametrize("text, name", [
    ("apply monocrotophas 36% sl", "monocrotophos"), ("spraying karbaril 3gr", "carbaryl"), ("కార్బొఫురాన్ 3 జి", "carbofuran"),
])
def test_misspelled_restricted_pesticides(text, name):
    assert restricted_in(text) == [name]


def test_a_database_from_another_model_is_refused(service, tmp_path):
    write_db(tmp_path / "old.db", CHUNKS, "some-other-model")
    assert ks.KnowledgeService(tmp_path / "old.db").search("fruit rot") == []


def test_crop_names_survive_the_database():
    for name in CROP_NAMES:
        assert ks._split_crops(f"rice {name} watermelon") == ["rice", name, "watermelon"]


@pytest.mark.parametrize("reply, wrong", [
    ("Use 2000 gm per hectare", []), ("Use 2,000 gm", []), ("Use 500 ml", ["500"]), ("లీటరుకు ౩ గ్రా", ["3"]),
    ("2000 gm per acre", ["2000"]), ("5 కిలోల వేపాకు", []), ("Spray 3 gm mancozeb", ["3"]), ("2000-2500 gm", ["2500"]), ("Wait 8 days", []),
])
def test_amounts_must_be_in_a_source(service, reply, wrong):
    hits = service.search("fruit rot", crop="Chilli")  # the 3 gm comes only from a call-centre answer with a pesticide
    assert ks.unsupported_amounts(reply, hits) == wrong


@pytest.mark.parametrize("old", [
    "एसीटामिप्रिड २० % एस पी दवा की 50 ग्राम की मात्रा प्रति एकर की दर से 150 से 200 लीटर पानी", "spray tilt 2g/lt", "Spray X 0.6gr/lit water",
])
def test_old_call_centre_doses_are_taken_out(old):
    clean = ks.without_amounts(old)
    assert not ks._amounts_are_safe(old) and "amount removed" in clean
    assert not any(n in clean for n in ("50 ग्राम", "200", "2g", "0.6"))


def test_fertiliser_and_seed_amounts_stay():
    assert ks._amounts_are_safe("urea 20g per litre") and ks._amounts_are_safe("Seed rate 25 kg per acre")


def test_a_made_up_dose_is_never_shown(service, monkeypatch):
    asked = []

    def model(allow_amounts=True, **_):
        asked.append(allow_amounts)
        return {"reply": "Spray 999 ml now"}

    monkeypatch.setattr(assistant, "knowledge_service", service)
    monkeypatch.setattr(assistant.llm_service, "generate_farmer_reply", model)
    answer = assistant.assistant_service.reply(AssistantChatRequest(message="fruit rot", crop="Chilli"))
    assert asked == [True, False]
    assert "999" not in answer.reply and "3 gm" not in answer.reply


def test_the_weather_summary_is_not_searched(monkeypatch):
    searched = []
    monkeypatch.setattr(assistant.knowledge_service, "is_ready", lambda: True)
    monkeypatch.setattr(assistant.knowledge_service, "search", lambda q, crop, state: searched.append(q) or [])
    monkeypatch.setattr(assistant.llm_service, "generate_farmer_reply", lambda **_: {"reply": "ok"})
    assistant.assistant_service.reply(AssistantChatRequest(message="[Session Weather: rain]\n\nFarmer Question: leaf curl"))
    assert searched == ["leaf curl"]


def test_the_answer_names_its_sources(service, monkeypatch):
    monkeypatch.setattr(assistant, "knowledge_service", service)
    monkeypatch.setattr(assistant.llm_service, "generate_farmer_reply", lambda **_: {"reply": "Captan 2000 gm per hectare"})
    answer = assistant.assistant_service.reply(AssistantChatRequest(message="fruit rot", crop="Chilli"))
    assert answer.sources == ["Register, page 4", "Guide, page 4", "Kcc, page 4"]


def test_a_recipe_is_found_by_its_own_heading():
    from app.services.knowledge_terms import preparation_names
    rows = [(1, "Bio-inputs > B. JIVAMRIT", "Ingredients cow dung 10kg"), (2, "Bio-inputs > C. GHANAJIVAMRIT", "Ingredients cow dung 100 kg"),
            (3, "Bio-inputs > semi-solid state jeevamrit", "Requirements for semi solid")]
    assert ks._recipe_rows(rows, set(preparation_names("जीवामृत कैसे बनाएं"))) == {1}
    assert ks._recipe_rows(rows, set(preparation_names("ghana jeevamrit"))) == {2}


@pytest.mark.parametrize("query, answer", [
    ("mousam ke bare me bataye?", "Today we expect: plus 30 C, heavy rain"), ("Wants to know release date", "will release the 18th Installment on 05th Oct 2024"),
    ("cotton", "2500-6100/qt-cotton"), ("vermicompost", "Vermicompost preparation is explained briefly."), ("LOW MILK", "LEVEL-2 EXPERT IS NOT PRESENT"),
    ("poultry disease", "CONTACT WITH BLOCK V.S."), ("rice", "ANSWER GIVEN IN DETAILS."), ("rice", "Call the officer on 9000000000 for this"),
])
def test_old_and_empty_calls_are_dropped(query, answer):
    from app.services.knowledge_terms import useless_call
    assert useless_call(query, answer)


@pytest.mark.parametrize("query, answer", [
    ("seed rate in groundnut", "sowing seed rate 80-100kg/ha"), ("rice after heavy rain", "Drain the field and apply potash 15 kg/acre"),
    ("stem borer in rice", "Spraying Neem seed kernel extract controls stem borer"), ("sigatoka", "Recommended bordeaux mixture"),
])
def test_real_advice_is_kept(query, answer):
    from app.services.knowledge_terms import useless_call
    assert not useless_call(query, answer)


def test_other_plants_are_known_by_their_heading():
    assert ks._other_plant("TAPIOCA [CASSAVA] (Manihot esculenta) > Varieties") == "tapioca"
    assert ks._other_plant("SOLANACEOUS VEGETABLES > Storage") == ""


def test_private_details_are_dropped():
    from app.services.knowledge_terms import useless_call
    assert useless_call("status of my application", "AB123456789 --- SOME FARMER NAME of the village")
    assert useless_call("my details", "the number is 1234 5678 9012 as told by farmer")


@pytest.mark.parametrize("question, live", [
    ("will it rain tomorrow", True), ("today chilli price in guntur", True), ("పీఎం కిసాన్ డబ్బు ఎప్పుడు", True), ("कल गुंटूर में बारिश होगी क्या", True),
    ("urea dose after rain in rice", False), ("seed rate for groundnut", False), ("rice blast control", False), ("kisan credit card loan", False),
])
def test_live_questions_are_not_answered_from_old_calls(question, live):
    from app.services.knowledge_terms import asks_live
    assert asks_live(question) is live


# --- States --------------------------------------------------------------------


def _state_chunk(state, text, crops=("rice",), title="Guide"):
    return {**_chunk("state_guide", f"RICE > {text[:9]}", list(crops), text), "title": title, "state": state}


@pytest.fixture
def by_state(tmp_path, monkeypatch):
    chunks = [
        _state_chunk("Punjab", "Sow PR 126 in June", title="PAU Punjab"), _state_chunk("Andhra Pradesh", "Sow MTU 1318 in July"),
        _state_chunk("Haryana, Delhi", "Sow HKR 47 in June"),
        {**_chunk("kcc", "rice variety", ["rice"], "Grow PR 114 in the field"), "state": "Punjab"},
        {**_chunk("kcc", "rice variety", ["rice"], "Grow BPT 5204 in the field"), "state": "Andhra Pradesh"},
    ]
    write_db(tmp_path / "s.db", chunks)
    monkeypatch.setattr(ks.embedding_service, "query", _near(0.9))
    return ks.KnowledgeService(tmp_path / "s.db")


def test_the_farmers_own_state_only(by_state):
    hits = by_state.search("rice sowing time", state="Andhra Pradesh")
    assert [h.text for h in hits if h.collection == "state_guide"] == ["Sow MTU 1318 in July"]
    assert next(h for h in hits if h.collection == "kcc").state == "Andhra Pradesh"


def test_a_chapter_for_two_states(by_state):
    assert "HKR 47" in by_state.search("rice sowing time", state="Delhi")[0].text


def test_a_state_in_the_question_wins(by_state):
    assert "PR 126" in by_state.search("rice sowing time in Punjab", state="Andhra Pradesh")[0].text


def test_another_state_is_labelled(by_state):
    hits = [h for h in by_state.search("rice sowing time", state="Bihar") if h.collection == "state_guide"]
    assert len(hits) == 1 and "another state" in hits[0].source


def test_pesticide_amounts_leave_the_state_guides_and_others_stay():
    text = ks.without_pesticide_amounts("Use 20 kg seed per acre. Apply 40 kg urea. Spray 200 ml Ayaan per acre. Repeat with 250 ml later.")
    assert "20 kg seed" in text and "40 kg urea" in text and "200" not in text and "250" not in text


@pytest.mark.parametrize("place, state", [
    ("Guntur", "Andhra Pradesh"), ("16.3067, 80.4365", "Andhra Pradesh"), ("గుంటూరు", "Andhra Pradesh"), ("Warangal", "Telangana"),
    ("Ludhiana", "Punjab"), ("Coimbatore", "Tamil Nadu"), ("Nashik, Maharashtra", "Maharashtra"), ("Hamirpur", ""), ("", ""), (None, ""), ("10.0, 60.0", ""),
])
def test_the_state_of_a_place(place, state):
    from app.services.india_places import state_of
    assert state_of(place) == state


# --- Adding, changing and removing files -----------------------------------------


def test_only_changed_passages_are_embedded_and_the_app_sees_them(tmp_path, monkeypatch):
    monkeypatch.setattr(ks.embedding_service, "query", _near(0.9))
    path, made = tmp_path / "k.db", []
    write_db(path, CHUNKS, made=made)
    assert len(made) == len(CHUNKS)
    service = ks.KnowledgeService(path)
    assert "Neemastra" in {h.section for h in service.search("fruit rot", crop="Chilli")}

    made.clear()
    changed = [c for c in CHUNKS if c["section"] != "Neemastra"]
    changed.insert(0, _state_chunk("Goa", "New advice on chilli fruit rot", crops=("chilli",)))
    result = write_db(path, changed, made=made)
    assert made == ["New advice on chilli fruit rot"] and (result["removed"], result["unchanged"]) == (1, len(CHUNKS) - 1)
    hits = service.search("fruit rot", crop="Chilli", state="Goa")  # the same running service, not restarted
    assert "New advice on chilli fruit rot" in {h.text for h in hits} and "Neemastra" not in {h.section for h in hits}
    assert "2000 gm" in next(h.text for h in hits if h.collection == "register")


def test_a_failed_update_changes_nothing(tmp_path, monkeypatch):
    path = tmp_path / "k.db"
    write_db(path, CHUNKS)
    broken = [*CHUNKS[2:], {**_chunk("guide", "x", [], "Some new text"), "page_end": None}]
    with pytest.raises(Exception):
        write_db(path, broken)
    conn = ks.connect(path)
    assert [conn.execute(f"SELECT count(*) FROM {t}").fetchone()[0] for t in ("chunks", "vectors")] == [len(CHUNKS)] * 2


def test_calls_from_other_states_do_not_compete_with_the_states_own_guide(by_state):
    assert "PR 114" not in " ".join(h.text for h in by_state.search("rice variety", state="Andhra Pradesh"))
    assert "PR 114" in " ".join(h.text for h in by_state.search("rice variety", state="Goa"))


@pytest.mark.parametrize("question, topic", [("गेहूं की बुवाई का सही समय क्या है?", "sowing"), ("వరి రకాలు", "varieties"), ("வாழை உரம்", "fertilizer"), ("rice", None)])
def test_topics_in_indian_languages(question, topic):
    from app.services.knowledge_terms import topic_words
    assert (topic in " ".join(topic_words(question))) if topic else topic_words(question) == []
