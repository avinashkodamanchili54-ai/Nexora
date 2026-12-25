"""A farmer's case from the call to the expert and back. Sarvam and the voice are replaced."""
import asyncio
import json
import re

from contextlib import contextmanager

import pytest
from fastapi.testclient import TestClient

from app.data import case_store, user_store
from app.main import app
from app.routers import auth, cases as case_routes
from app.services import case_flow, knowledge_terms
from app.services.call_agent_service import TEXT, CallAgentService
from app.services.case_flow import SAY
from app.services.recommendation_service import DISEASE_DB
from tests.test_call_agent import model, say, use  # noqa: F401
from tests.test_exotel_live import path  # noqa: F401
from tests.test_vobiz_phone import phone  # noqa: F401

client = TestClient(app, raise_server_exceptions=False)
OFFER = dict(crop="rice", crop_age="40 days", symptoms="brown spots with yellow edges", place="Tenali", urgent=True,
             summary="నలభై రోజుల వరి ఆకులపై గోధుమ మచ్చలు.")


class Caller:
    """One phone call, in words and keys."""

    def __init__(self, language="te", number="+919000000001"):
        self.service, self.language, self.number = CallAgentService(), language, number

    def says(self, text):
        return asyncio.run(self.service.phone_reply("c1", self.language, text, caller=self.number))

    def presses(self, keys):
        for key in keys:
            work = self.service.phone_key("c1", self.language, key, self.number)
        return work if work in (None, case_flow.QUIET) else asyncio.run(work())


def saved():
    return case_store.waiting_first()


def opened(model, **more):  # noqa: F811
    model.replies.append(use("offer_expert", **{**OFFER, **more}))
    caller = Caller()
    assert "పంపాలా" in caller.says("నలభై రోజుల వరి, ఆకులపై మచ్చలు, నిపుణుడికి చెప్పండి")
    return caller


def test_yes_saves_one_case_and_speaks_its_number(model):  # noqa: F811
    caller = opened(model)
    assert not saved()  # nothing before the yes
    reply = caller.says("అవును పంపండి")
    case = case_store.get(saved()[0]["number"])
    assert reply.count(", ".join(case["number"])) == 2 and re.fullmatch("[1-9]{6}", case["number"])
    assert (case["crop"], case["crop_age"], case["urgent"], case["caller"], case["status"]) == ("rice", "40 days", True, "9000000001", "open")
    assert [e["kind"] for e in case["events"]] == ["consent", "words"] and "నలభై రోజుల" in case["events"][1]["text"]
    model.replies += [use("offer_expert", **OFFER), say("సరే")]
    assert caller.says("మళ్ళీ నిపుణుడికి పంపండి") == "సరే" and len(saved()) == 1


@pytest.mark.parametrize("answer", ["వద్దు", "లేదు, పంపకండి", "నాకు అవును అనిపించడం లేదు"])
def test_no_saves_nothing(model, answer):  # noqa: F811
    assert opened(model).says(answer) == SAY["declined"]["te"] and not saved()


def test_keys_answer_the_permission_question(model):  # noqa: F811
    assert opened(model).presses("2") == SAY["declined"]["te"] and not saved()
    assert "కేసు నంబర్" in opened(model).presses("1") and len(saved()) == 1


def test_unclear_answer_is_asked_once_then_dropped(model):  # noqa: F811
    caller = opened(model)
    assert caller.says("వర్షం వస్తుందా") == SAY["yes_or_no"]["te"]
    model.replies.append(say("మీ ఊరు ఏది?"))
    assert caller.says("వర్షం వస్తుందా") == "మీ ఊరు ఏది?" and not saved()
    model.replies.append(say("చెప్పండి"))
    assert caller.says("సరే") == "చెప్పండి" and not saved()  # an old yes no longer counts


def test_emergency_comes_before_the_case(model):  # noqa: F811
    assert opened(model).says("మా నాన్న పురుగుల మందు తాగాడు") == TEXT["poisoning"]["te"] and not saved()


@pytest.mark.parametrize("gap", [{"crop_age": ""}, {"crop": ""}, {"symptoms": " "}, {"crop_age": "unknown"}])
def test_missing_details_are_asked_for_not_guessed(model, gap):  # noqa: F811
    model.replies += [use("offer_expert", **{**OFFER, **gap}), say("మీ పంట వయసు ఎంత?")]
    assert Caller().says("నిపుణుడికి చెప్పండి") == "మీ పంట వయసు ఎంత?"
    assert "Do not guess" in model.seen[-1][-1]["content"]


def test_request_for_an_expert_is_remembered(model):  # noqa: F811
    model.replies += [use("offer_expert", **{**OFFER, "crop_age": ""}), say("మీ పంట వయసు ఎంత?"), use("offer_expert", **OFFER)]
    caller = Caller()
    caller.says("నిపుణుడికి చెప్పండి")
    assert "పంపాలా" in caller.says("నలభై రోజులు")
    assert model.forced == ["offer_expert", "", "offer_expert"]


def test_unsafe_summary_is_not_read_out(model):  # noqa: F811
    model.replies.append(use("offer_expert", **{**OFFER, "summary": "వరికి ట్రైసైక్లజోల్ 5 గ్రాములు కొట్టారు."}))
    assert "గ్రాములు" not in Caller().says("నిపుణుడికి చెప్పండి")


def test_storage_failure_is_admitted(model, monkeypatch):  # noqa: F811
    caller = opened(model)
    monkeypatch.setattr(case_store, "create", lambda **_: 1 / 0)
    assert caller.presses("1") == SAY["not_saved"]["te"]


def make(**more):
    return case_store.create(**{**dict(language="te", crop="rice", crop_age="40 days", symptoms="brown spots"), **more})


@pytest.fixture
def expert(signed_in, monkeypatch):
    monkeypatch.setattr(auth, "EXPERT_USER_IDS", {"expert-1"})
    monkeypatch.setattr(case_routes.weather_service, "get_alert", lambda **_: None)
    signed_in("expert-1", "9000000009")
    return client


def write(number, kind, text):
    return client.post(f"/api/cases/{number}/answer", json={"kind": kind, "text": text})


ADVICE = "పొలంలో నీరు నిల్వ లేకుండా చూడండి."


def test_the_whole_journey(expert):
    number = make()
    assert Caller().presses("1") == SAY["enter"]["te"]
    caller = Caller()
    caller.presses("1")
    assert caller.presses(number[:5]) is case_flow.QUIET
    assert caller.presses(number[5]) == SAY["waiting"]["te"]
    assert write(number, "question", "ఆకు వెనుక పురుగులు ఉన్నాయా?").json()["status"] == "needs_info"
    caller.presses("1")
    assert "పురుగులు ఉన్నాయా" in caller.presses(number)
    assert caller.says("లేదు, పురుగులు లేవు") == SAY["answer_sent"]["te"]
    assert case_store.get(number)["status"] == "open"
    assert write(number, "reply", ADVICE).json()["status"] == "answered"
    caller.presses("1")
    heard = caller.presses(number)
    assert ADVICE in heard and SAY["outcome"]["te"] in heard
    assert caller.presses("3") == SAY["worse"]["te"]
    case = case_store.get(number)
    assert case["status"] == "open" and case["urgent"]
    write(number, "visit", "వ్యవసాయ అధికారి మీ పొలానికి రావాలి.")
    caller.presses("1")
    caller.presses(number)
    assert caller.says("ఇప్పుడు మెరుగైంది") == SAY["better"]["te"]
    case = case_store.get(number)
    assert case["status"] == "closed" and [e["kind"] for e in case["events"]] == [
        "consent", "question", "farmer_answer", "reply", "heard", "worse", "visit", "heard", "better"]
    assert write(number, "reply", ADVICE).status_code == 409


def test_case_number_can_be_spoken_and_guessing_is_stopped():
    number = make()
    caller = Caller()
    assert caller.says("నా కేసు జవాబు చెప్పండి") == SAY["enter"]["te"]
    assert caller.says(" ".join(number)) == SAY["waiting"]["te"]
    wrong = "111111" if number != "111111" else "222222"
    caller.presses("1")
    assert [caller.presses(wrong) for _ in range(3)] == [SAY["wrong"]["te"], SAY["wrong"]["te"], SAY["too_many"]["te"]]
    assert caller.presses("1") == SAY["too_many"]["te"]


@pytest.mark.parametrize("text, meaning", [("తగ్గలేదు", None), ("తగ్గింది", "better"), ("ఇంకా ఎక్కువైంది", "worse"), ("అలాగే ఉంది", "same"), ("पहले से बेहतर है", "better")])
def test_better_or_worse_in_words(text, meaning):
    assert case_flow.outcome(text) == meaning


def test_only_experts_open_cases(signed_in):
    number = make()
    assert client.get("/api/cases").status_code == 403 and client.get(f"/api/cases/{number}").status_code == 403
    assert write(number, "reply", ADVICE).status_code == 403
    app.dependency_overrides.clear()
    assert client.get("/api/cases").status_code == 401


@pytest.mark.parametrize("text, reason", [("ట్రైసైక్లజోల్ కొట్టండి అని చెప్పండి", "pesticide"), ("ఎకరాకు 50 కిలోల యూరియా వేయండి", "amount"), ("Drain the field and wait", "Telugu")])
def test_expert_text_is_checked_before_a_farmer_hears_it(expert, text, reason):
    number = make()
    result = write(number, "reply", text)
    assert result.status_code == 422 and reason in result.json()["error"]["message"] and case_store.get(number)["status"] == "open"


def test_urgent_waiting_cases_come_first(expert):
    calm, urgent, answered = make(), make(urgent=True), make(urgent=True)
    write(answered, "reply", ADVICE)
    assert [c["number"] for c in client.get("/api/cases").json()] == [urgent, calm, answered]
    assert "caller" not in client.get("/api/cases").json()[0]


def test_daily_limit(monkeypatch):
    monkeypatch.setattr(case_store, "MAX_NEW_PER_DAY", 1)
    make()
    with pytest.raises(case_store.CaseError):
        make()


def test_one_caller_cannot_use_up_the_day():
    for _ in range(case_store.MAX_PER_CALLER):
        make(caller="+919000000001")
    with pytest.raises(case_store.CaseError):
        make(caller="09000000001")
    assert make(caller="+919000000002") and make()


def test_another_phone_can_listen_but_not_change_the_case(expert):
    number = make(caller="+919000000001")
    write(number, "reply", ADVICE)
    other = Caller(number="+919000000002")
    other.presses("1")
    heard = other.presses(number)
    assert ADVICE in heard and SAY["other_phone"]["te"] in heard and SAY["outcome"]["te"] not in heard
    assert other.presses("2") is None and case_store.get(number)["status"] == "answered"
    write(number, "question", "ఆకు వెనుక పురుగులు ఉన్నాయా?")
    other.presses("1")
    other.presses(number)
    assert case_store.get(number)["status"] == "needs_info"
    owner = Caller(number="09000000001")  # the same phone, written another way
    owner.presses("1")
    owner.presses(number)
    assert owner.says("లేదు") == SAY["answer_sent"]["te"]


def test_farmer_can_reopen_a_closed_case(expert):
    number = make()
    write(number, "reply", ADVICE)
    caller = Caller()
    for key, status in (("1", "closed"), ("3", "open")):
        caller.presses("1")
        assert SAY["outcome"]["te"] in caller.presses(number)
        caller.presses(key)
        assert case_store.get(number)["status"] == status


@pytest.mark.parametrize("written", ["9000000009", "+91 90000 00009", "09000000009", "919000000009", "00919000000009"])
def test_one_number_is_one_account(written):
    fields = dict(name="A", password="secret-1")
    assert auth.RegisterRequest(phone=written, **fields).phone == "9000000009"
    with pytest.raises(ValueError):
        auth.RegisterRequest(phone="000" + "9000000009", **fields)


def test_expert_access_follows_the_account_not_the_number(monkeypatch):
    monkeypatch.setattr(auth, "EXPERT_USER_IDS", {"expert-1"})
    assert auth.is_expert({"user_id": "expert-1", "phone": "1"})
    assert not auth.is_expert({"user_id": "someone", "phone": "9000000009"}) and not auth.is_expert({})


def test_token_of_another_account_is_refused(monkeypatch):
    monkeypatch.setattr(auth, "get_user", lambda _: {"user_id": "expert-1", "phone": "9000000009"})
    token = auth.create_access_token({"phone": "9000000009", "user_id": "someone"})
    assert client.get("/api/auth/me", headers={"Authorization": f"Bearer {token}"}).status_code == 401


def test_keys_and_caller_number_on_a_live_call(phone, path):  # noqa: F811
    number = make()

    def spoke(ws):
        while (event := ws.receive_json())["event"] != "mark":
            pass
        ws.send_json({"event": "mark", "stream_sid": "MZ1", "mark": event["mark"]})

    with phone.websocket_connect(path) as ws:
        ws.send_json({"event": "start", "stream_sid": "MZ1", "start": {"stream_sid": "MZ1", "call_sid": "CA1", "from": "+919000000001"}})
        spoke(ws)
        for i, digit in enumerate("1" + number):
            ws.send_json({"event": "dtmf", "stream_sid": "MZ1", "dtmf": {"digit": digit, "duration": "120"}})
            if i == 0:
                spoke(ws)
        spoke(ws)
    assert [t for _, t in phone.spoken][1:] == [SAY["enter"]["te"], SAY["waiting"]["te"]]


def test_database_down_is_not_called_a_wrong_password(monkeypatch):
    """An outage must read as an outage. Telling a farmer their password is wrong when the database
    is simply unreachable sends them to reset a password that was never the problem.

    The outage is simulated at _cursor, the point where every query actually reaches the database,
    so this still holds however the connection is obtained underneath.
    """
    @contextmanager
    def down():
        raise user_store.DatabaseUnavailable("down")
        yield  # pragma: no cover - never reached, keeps this a generator

    monkeypatch.setattr(user_store, "_cursor", down)
    result = client.post("/api/auth/login", json={"phone": "9000000001", "password": "whatever"})
    assert result.status_code == 503 and "database" in result.json()["error"]["message"]


def test_no_unsourced_dose_is_shown():
    for item in DISEASE_DB.values():
        text = " ".join(item["treatments"] + item["organic_controls"] + item["preventions"])
        assert item["treatments"] and not re.search(r"\d\s*(ml|g|gm|kg|ppm|l)\b", text, re.I), text
        assert not knowledge_terms.restricted_in(text), text


def test_wrong_sign_up_details_get_a_clear_message():
    result = client.post("/api/auth/register", json={"name": "A", "phone": "123", "password": "my-secret"})
    assert result.status_code == 422 and result.json()["error"]["message"] == "Enter a 10 digit phone number"
    result = client.post("/api/auth/register", json={"name": "A", "phone": "9000000001", "password": "abc12"})
    assert result.status_code == 422 and "abc12" not in result.text
