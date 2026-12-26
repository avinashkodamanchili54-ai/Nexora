"""The spray diary and the buyer page: nothing guessed, nothing called safe, and nothing shown without a yes."""
import uuid
from datetime import date, timedelta

import pytest

from app.data import spray_store, store, user_store
from app.routers import auth
from app.services import agent_tools, medicine_answer, spray_diary
from tests.conftest import needs_db

TODAY = date.today().isoformat()


def test_acephate_on_chilli_is_a_risk_and_not_on_paddy():
    assert spray_diary.judge("chilli", "Acephate 75 SP", [])["market"] == "china"
    assert spray_diary.judge("chilli", "ఎసిఫేట్", [])["status"] == "avoid"
    assert spray_diary.judge("rice", "acephate", [])["market"] == ""


def test_a_buyers_own_list_counts():
    found = spray_diary.judge("chilli", "Fipronil 5 SC", [{"name": "Guntur Spices", "avoid": ["fipronil"]}])
    assert found["status"] == "avoid" and found["refused_by"] == ["Guntur Spices"]


def test_an_unknown_product_is_never_waved_through():
    found = spray_diary.judge("chilli", "Super Magic Tonic", [])
    assert found["status"] == "check" and not found["days"]


def test_no_warning_is_never_called_safe():
    for said in spray_diary.TEXT.values():
        assert "{product}" in said["none"]
    assert "does not mean it is safe" in spray_diary.TEXT["en"]["none"]


def test_every_language_has_every_sentence():
    for said in spray_diary.TEXT.values():
        assert set(said) == set(spray_diary.TEXT["en"])


@pytest.mark.parametrize("change, asks", [
    ({"sprayed_on": ""}, "day"), ({"sprayed_on": (date.today() + timedelta(days=1)).isoformat()}, "day"), ({"crop": ""}, "crop"), ({"product": ""}, "medicine")])
def test_what_is_missing_is_asked_for(change, asks):
    out = spray_diary.details({"product": "acephate", "crop": "chilli", "sprayed_on": TODAY, **change})
    assert asks in out["error"].lower() and out["what_to_do"]


def test_the_longest_printed_waiting_period_is_used():
    assert spray_diary.look_up("chilli", "acephate")["days"] == 7


@pytest.mark.parametrize("said, tool", [
    ("I sprayed acephate on my chilli yesterday", "record_spray"), ("నిన్న మిర్చికి ఎసిఫేట్ కొట్టాను", "record_spray"),
    ("मैंने कल मिर्च पर एसीफेट छिड़का", "record_spray"), ("I sprayed acephate but thrips are still there, what next?", ""),
    ("Is acephate fine for export chilli?", "check_export_risk"), ("Which medicine for thrips in chilli?", ""), ("I sprayed water", "")])
def test_the_right_tool_is_forced(said, tool):
    assert spray_diary.must_use(said) == tool


def test_a_risky_medicine_comes_last_and_with_a_warning():
    found = medicine_answer.medicines("chilli", "thrips", 500)
    risky = [bool(m.market) for m in found]
    assert any(risky) and risky == sorted(risky)
    line = " ".join(medicine_answer._said(next(m for m in found if m.market), medicine_answer.TEXT["te"], None))
    assert "చైనా" in line


def test_the_question_is_asked_before_saving():
    tool, ctx = agent_tools.REGISTRY["record_spray"], agent_tools.Context(user_id="x", language="te")
    args = tool.prepare(ctx, {"product": "acephate", "crop": "chilli", "sprayed_on": TODAY})
    said = agent_tools.confirmation_for(tool, args, "te")
    assert "acephate" in said and "చెప్పలేదు" not in said and tool.writes


@pytest.fixture
def people():
    store.migrate()
    made = [user_store.create_user(phone=f"5{uuid.uuid4().int % 10**9:09d}", name=n, password_hash="x", preferred_language="en",
                                   crop_type="Chilli", crop_mode="general")["user_id"] for n in ("Test farmer", "Test buyer")]
    yield made
    with store.database() as run:
        run("DELETE FROM public.users WHERE user_id = ANY(%s)", made)


@needs_db
def test_a_buyer_sees_a_diary_only_between_yes_and_stop(people):
    farmer, owner = people
    buyer = spray_store.save_buyer(owner, "Guntur Spices", ["fipronil"])
    assert len(buyer["code"]) == 6 and spray_store.save_buyer(owner, "New name", [])["code"] == buyer["code"]
    ctx = agent_tools.Context(user_id=farmer, channel="phone")
    out = spray_diary.record(farmer, {"product": "Acephate 75 SP", "crop": "mirchi", "sprayed_on": TODAY}, "en", "phone")
    assert "China" in out["say"] and "Do not harvest before" in out["say"]
    assert spray_diary.for_buyer(buyer) == []
    assert "New name" in agent_tools.REGISTRY["join_buyer"].handler(ctx, {"code": buyer["code"]})["say"]
    [seen] = spray_diary.for_buyer(buyer)
    assert seen["risk"] == "avoid" and seen["name"] == "Test farmer" and "phone" not in seen
    assert not spray_store.remove(owner, out["spray_id"]), "only the farmer may take an entry out"
    assert spray_store.remove(farmer, out["spray_id"])
    [seen] = spray_diary.for_buyer(buyer)
    assert seen["sprays"] == [] and seen["removed"] == 1 and seen["risk"] == "check"
    agent_tools.REGISTRY["stop_sharing_diary"].handler(ctx, {})
    assert spray_diary.for_buyer(buyer) == []


def test_the_buyer_page_is_closed_to_others(monkeypatch):
    from fastapi.testclient import TestClient
    from app.main import app
    app.dependency_overrides[auth._get_current_user] = lambda: {"user_id": "farmer"}
    try:
        client = TestClient(app)
        assert client.get("/api/buyer").status_code == 403
        assert client.post("/api/sprays/buyers", json={"code": "123456", "agreed": False}).status_code == 422
    finally:
        app.dependency_overrides.pop(auth._get_current_user, None)


def test_the_phone_reads_back_the_medicine_and_the_day(monkeypatch):
    """The safety check once cut both out, so a farmer said yes without hearing them."""
    import asyncio
    import json
    from types import SimpleNamespace as N
    from app.services import call_agent_service as phone

    async def chat(messages, tools=None, must_use=""):
        assert must_use == "record_spray"
        call = N(id="1", function=N(name="record_spray", arguments=json.dumps({"product": "acephate", "crop": "chilli", "sprayed_on": TODAY})))
        return N(content="", tool_calls=[call])

    async def nothing(*a, **k):
        return phone.farm_context.NOTHING
    monkeypatch.setattr(phone.sarvam_service, "chat", chat)
    monkeypatch.setattr(phone.farm_context, "ready", nothing)
    monkeypatch.setattr(phone, "get_user", lambda number: None)
    said = asyncio.run(phone.CallAgentService().phone_reply("spray-1", "te", "ఈ రోజు మిర్చికి ఎసిఫేట్ కొట్టాను", seconds=20, caller="9000000009"))
    assert "acephate" in said and spray_diary.shown(date.today()) in said and "1800" not in said


def test_a_busy_database_is_waited_for(monkeypatch):
    from psycopg2.pool import PoolError
    tries = []

    class Pool:
        closed = False

        def getconn(self):
            tries.append(1)
            if len(tries) < 3:
                raise PoolError("connection pool exhausted")
            return "free"
    assert user_store.take(Pool()) == "free"
    tries.clear()
    monkeypatch.setattr(user_store, "WAIT_SECONDS", 0)
    with pytest.raises(PoolError):
        user_store.take(Pool())
