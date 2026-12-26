"""Crop waste: no price is guessed, no phone number leaks before a yes, and the commission is the buyer's."""
import uuid

import pytest

from app.data import field_store, spray_store, store, user_store, waste_store
from app.services import agent_tools, waste_market as market
from tests.conftest import needs_db


@pytest.fixture(autouse=True)
def no_farm(monkeypatch):
    monkeypatch.setattr(field_store, "list_fields", lambda user_id: [])


@pytest.mark.parametrize("args, asks", [({"acres": 2, "place": "X"}, "crop"), ({"crop": "paddy", "place": "X"}, "amount"), ({"crop": "paddy", "acres": 2}, "village")])
def test_what_is_missing_is_asked_for(args, asks):
    out = market.details("u", args)
    assert asks in out["error"].lower() and out["what_to_do"]


def test_the_saved_village_is_used(monkeypatch):
    monkeypatch.setattr(field_store, "list_fields", lambda user_id: [{"land": {"village": "Tenali"}, "district": "Guntur"}])
    assert market.details("u", {"crop": "paddy", "acres": 2})["place"] == "Tenali"


@pytest.mark.parametrize("said, tool", [
    ("I want to sell my paddy straw", "sell_crop_waste"), ("నా వరి గడ్డి అమ్మాలి", "sell_crop_waste"), ("मुझे पराली बेचनी है", "sell_crop_waste"),
    ("Any offers for my straw?", "get_waste_offers"), ("I accept the offer", "accept_waste_offer"), ("ధర ఒప్పుకుంటున్నాను", "accept_waste_offer"),
    ("I do not accept the price", ""), ("Is paddy straw good mulch?", ""), ("What is the price of chilli?", ""), ("Which medicine for stalk rot in maize?", "")])
def test_the_right_tool_is_forced(said, tool):
    assert market.must_use(said) == tool


def test_every_language_has_every_sentence_and_waste_name():
    for said in market.TEXT.values():
        assert set(said) == set(market.TEXT["en"])
    for names in market.KINDS.values():
        assert set(names) == set(market.TEXT)


def test_the_question_names_what_is_listed_and_who_gets_the_number():
    ctx, tool = agent_tools.Context(user_id="u", language="te"), agent_tools.REGISTRY["sell_crop_waste"]
    said = agent_tools.confirmation_for(tool, tool.prepare(ctx, {"crop": "paddy", "kind": "straw", "acres": 2, "place": "Tenali"}), "te")
    assert "2 ఎకరాలు" in said and "Tenali" in said and "చెప్పలేదు" not in said
    assert "phone number" in agent_tools.REGISTRY["accept_waste_offer"].confirm


@pytest.fixture
def people():
    store.migrate()
    made = [user_store.create_user(phone=f"5{uuid.uuid4().int % 10**9:09d}", name=n, password_hash="x", preferred_language="en",
                                   crop_type="Chilli", crop_mode="general")["user_id"] for n in ("Test farmer", "Test buyer", "Other buyer")]
    buyers = [spray_store.save_buyer(made[1], "Bio One", [])["buyer_id"], spray_store.save_buyer(made[2], "Bio Two", [])["buyer_id"]]
    yield made[0], *buyers
    with store.database() as run:
        run("DELETE FROM public.users WHERE user_id = ANY(%s)", made)


@needs_db
def test_a_sale_from_listing_to_payment(people):
    farmer, one, two = people
    lot = market.list_lot(farmer, {"crop": "paddy", "kind": "straw", "acres": 2, "place": "Tenali"}, "en")["lot_id"]
    [seen] = [x for x in waste_store.open_lots(one) if x["lot_id"] == lot]
    assert not {"name", "phone", "user_id"} & set(seen), "a buyer must not know whose it is yet"
    assert "no offer yet" in market.read_offers(farmer, "en")["say"] and market.best_offer(farmer)["error"]

    assert waste_store.offer(one, lot, 1000) and waste_store.offer(two, lot, 1200)
    best = market.best_offer(farmer)
    assert best["buyer"] == "Bio Two" and "1200 rupees" in market.read_offers(farmer, "en")["say"]

    assert waste_store.offer(two, lot, 900)
    assert market.accept(farmer, best, "en")["error"], "the price changed after the farmer heard it"
    best = market.best_offer(farmer)
    assert best["price"] == "1000" and not waste_store.accept("someone else", best["offer_id"], 1000)
    assert "Bio One" in market.accept(farmer, best, "en")["say"]
    assert market.accept(farmer, best, "en")["error"] and not waste_store.offer(two, lot, 5000) and not waste_store.cancel(farmer, lot)
    assert waste_store.deals(two) == [] and waste_store.deals(one)[0]["phone"]

    assert not waste_store.collected(two, lot, 3, market.COMMISSION) and not waste_store.paid(farmer, lot)
    assert waste_store.collected(one, lot, 2.5, market.COMMISSION) and not waste_store.collected(one, lot, 9, market.COMMISSION)
    [deal] = waste_store.deals(one)
    assert deal["amount"] == 2500 and deal["commission"] == 125
    assert waste_store.paid(farmer, lot) and waste_store.of_farmer(farmer)[0]["status"] == "paid"


@needs_db
def test_two_lots_with_offers_are_not_guessed_between(people):
    farmer, one, _ = people
    for crop in ("paddy", "cotton"):
        waste_store.offer(one, market.list_lot(farmer, {"crop": crop, "kind": "other", "acres": 1, "place": "Tenali"}, "en")["lot_id"], 800)
    assert "more than one" in market.best_offer(farmer)["error"] and market.best_offer(farmer, "cotton")["crop"] == "cotton"


def test_a_plain_yes_to_an_offer_means_accept():
    for language, said in market.TEXT.items():
        assert market.must_use("yes", f"Rice straw: Bio offers 900. {said['how']}") == "accept_waste_offer", language
    assert market.must_use("yes", "Shall I save it?") == ""


OFFER = {"lot_id": "l", "crop": "cotton", "kind": "stalks", "status": "open", "offers": [{"offer_id": "o", "buyer": "Bio One", "price": 1100}]}


def test_accepting_never_depends_on_the_model(monkeypatch):
    """It once said "I am confirming the price" with nothing saved."""
    import asyncio
    from app.services import call_agent_service as phone, web_agent_service as web

    async def no_model(*args, **kwargs):
        raise AssertionError("the model must not be asked")
    taken = []
    monkeypatch.setattr(waste_store, "of_farmer", lambda user_id: [OFFER])
    monkeypatch.setattr(waste_store, "accept", lambda *args: taken.append(args) or True)
    monkeypatch.setattr(phone.sarvam_service, "chat", no_model)
    monkeypatch.setattr(web, "_record", lambda *args, **kwargs: None)
    monkeypatch.setattr(web.WebAgentService, "_ask", no_model)

    service = phone.CallAgentService()
    session = service._phone_session("t", "en", "")
    session.user_id = "u"
    asked = asyncio.run(service._think(session, "I accept the price"))
    assert "Bio One pays 1100" in asked["reply"] and session.pending_write and not taken
    assert asyncio.run(service._think(session, "yes"))["outcome"] == "saved" and taken == [("u", "o", 1100.0)]

    agent = web.WebAgentService()
    chat = web.Session(session_id="s", user_id="u", language="en", profile="")
    asked = asyncio.run(agent._think(chat, "I accept the price"))
    assert asked["outcome"] == "confirm" and chat.pending_write.arguments["offer_id"] == "o" and len(taken) == 1
