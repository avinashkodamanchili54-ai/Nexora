"""A farmer's case sent from the app, from the first message to the outcome."""
import pytest
from fastapi.testclient import TestClient

from app.data import case_store
from app.main import app
from app.routers import auth, cases as case_routes
from app.services import case_flow

client = TestClient(app, raise_server_exceptions=False)
NEW = dict(language="te", crop="Paddy (Rice)", crop_age="40 days", symptoms="Brown spots with yellow edges on the leaves",
           place="Tenali, Guntur", agreed=True)
ADVICE = "పొలంలో నీరు నిల్వ లేకుండా చూడండి."


@pytest.fixture
def be(monkeypatch):
    """Signs in as the named account."""
    monkeypatch.setattr(auth, "EXPERT_USER_IDS", {"expert-1"})
    monkeypatch.setattr(case_routes.weather_service, "get_alert", lambda **_: None)

    def sign_in(user_id, phone="9000000001"):
        app.dependency_overrides[auth._get_current_user] = lambda: {"user_id": user_id, "phone": phone}
    yield sign_in
    app.dependency_overrides.pop(auth._get_current_user, None)


def send(**more):
    return client.post("/api/my-cases", json={**NEW, **more})


def update(number, kind, text=""):
    return client.post(f"/api/my-cases/{number}/update", json={"kind": kind, "text": text})


def expert(be, number, kind, text=ADVICE):
    be("expert-1")
    return client.post(f"/api/cases/{number}/answer", json={"kind": kind, "text": text})


def test_the_whole_journey(be):
    be("farmer-1")
    number = send().json()["number"]
    assert update(number, "better").status_code == 409  # no reply yet
    seen = expert(be, number, "question", "మచ్చలు ఎప్పుడు మొదలయ్యాయి?").json()
    assert seen["from_app"] and seen["caller"] == ""
    be("farmer-1")
    assert update(number, "better").status_code == 409 and update(number, "farmer_answer").status_code == 422
    assert update(number, "farmer_answer", "మూడు రోజుల క్రితం").json()["status"] == "open"
    expert(be, number, "reply")
    be("farmer-1")
    mine = client.get(f"/api/my-cases/{number}").json()
    assert mine["events"][-1]["text"] == ADVICE and "expert-1" not in str(mine) and "caller" not in mine
    assert update(number, "worse").json()["urgent"] is True
    expert(be, number, "visit")
    be("farmer-1")
    assert update(number, "better").json()["status"] == "closed"


def test_nothing_is_saved_without_a_yes(be):
    be("farmer-1")
    assert send(agreed=False).status_code == 422
    assert client.post("/api/my-cases", json={k: v for k, v in NEW.items() if k != "agreed"}).status_code == 422
    assert client.get("/api/my-cases").json() == []


def test_another_farmer_cannot_see_or_change_it(be):
    be("farmer-1")
    number = send().json()["number"]
    be("farmer-2")
    assert client.get("/api/my-cases").json() == []
    assert client.get(f"/api/my-cases/{number}").status_code == 404 and update(number, "better").status_code == 404
    assert client.get("/api/cases").status_code == 403


def test_a_phone_case_is_not_shown_to_an_account_with_that_number(be):
    number = case_store.create(language="te", crop="rice", crop_age="40 days", symptoms="spots", caller="+919000000001")
    be("farmer-1", "9000000001")
    assert client.get("/api/my-cases").json() == [] and client.get(f"/api/my-cases/{number}").status_code == 404


def test_poisoning_gets_the_helpline_not_a_case(be):
    be("farmer-1")
    reply = send(language="en", symptoms="My brother drank pesticide and is vomiting")
    assert reply.status_code == 409 and any(c.isdigit() for c in reply.json()["error"]["message"])
    assert client.get("/api/my-cases").json() == []


def test_three_a_day_for_each_account(be):
    be("farmer-1")
    assert [send().status_code for _ in range(4)] == [201, 201, 201, 429]
    be("farmer-2")
    assert send().status_code == 201


def test_app_case_can_be_heard_by_phone():
    number = case_store.create(language="te", crop="rice", crop_age="40 days", symptoms="spots", user_id="farmer-1")
    assert case_store.same_phone(case_store.get(number)["caller"], "+919000000001") is None
    assert case_flow.case_store is case_store


def test_login_is_needed():
    assert client.get("/api/my-cases").status_code == 401 and send().status_code == 401


def test_land_details_are_cleaned_and_limited():
    farm = auth.UpdateProfileRequest(farm_profile={"land": {"village": "  Tenali ", "survey_number": "12/3", "password": "x", "mandal": ""}}).farm_profile
    assert farm["land"] == {"village": "Tenali", "survey_number": "12/3"}
    assert auth.UpdateProfileRequest(farm_profile={"land": "x"}).farm_profile == {"land": {}}
    with pytest.raises(ValueError):
        auth.UpdateProfileRequest(farm_profile={"land": {"village": "x" * 61}})


def test_saving_the_map_keeps_the_land_details(monkeypatch):
    user = {"user_id": "farmer-1", "phone": "9000000001", "farm_profile": {"land": {"village": "Tenali"}}}
    monkeypatch.setattr(auth, "update_user", lambda _phone, updates: {**user, **updates})
    app.dependency_overrides[auth._get_current_user] = lambda: user
    try:
        put = lambda farm: client.put("/api/auth/update-profile", json={"farm_profile": farm}).json()["farm_profile"]  # noqa: E731
        assert put({"location": "Guntur"})["land"] == {"village": "Tenali"}
        assert put({"land": {}})["land"] == {}
    finally:
        app.dependency_overrides.pop(auth._get_current_user, None)
