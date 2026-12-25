"""Call agent tests. Sarvam is replaced by a script, so no key or credit is used.
They prove the code around the model. They do not measure how well the real model answers."""

import asyncio
import json
from types import SimpleNamespace as NS

import pytest
from fastapi.testclient import TestClient

from app.main import app
from app.models.schemas import WeatherAlert
from app.routers.auth import _get_current_user
from app.services import call_agent_service as agent_module
from app.services import call_safety, call_tools
from app.services.auth_service import create_access_token
from app.services.call_agent_service import TEXT, CallAgentService
from app.services.sarvam_service import SarvamUnavailable, sarvam_service

client = TestClient(app)
USER = {"user_id": "u1", "crop_type": "Paddy (Rice)", "farm_profile": {"location": "Tenali"}}


def say(text):
    return NS(content=text, tool_calls=None)


def use(name, **arguments):
    return NS(content=None, tool_calls=[NS(id="c1", function=NS(name=name, arguments=json.dumps(arguments)))])


def auth(user_id="u1"):
    return {"Authorization": f"Bearer {create_access_token({'user_id': user_id})}"}


@pytest.fixture
def model(monkeypatch):
    """model.replies is what Sarvam 'says', in order. model.seen is what it was sent."""
    fake = NS(replies=[], seen=[], forced=[], heard="My rice has spots")

    async def chat(messages, tools=None, must_use=""):
        fake.forced.append(must_use)
        fake.seen.append([dict(m) for m in messages])
        reply = fake.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return reply

    async def transcribe(audio, content_type, language):
        if isinstance(fake.heard, Exception):
            raise fake.heard
        return fake.heard

    monkeypatch.setenv("SARVAM_API_KEY", "test-only")
    monkeypatch.setattr(sarvam_service, "chat", chat)
    monkeypatch.setattr(sarvam_service, "transcribe", transcribe)
    fresh = CallAgentService()
    monkeypatch.setattr("app.routers.call_agent.call_agent_service", fresh)
    fake.service = fresh
    app.dependency_overrides[_get_current_user] = lambda: USER
    yield fake
    app.dependency_overrides.pop(_get_current_user, None)


def start(language="en"):
    return client.post("/api/call/start", json={"language": language}, headers=auth()).json()["session_id"]


def turn(sid, text, user_id="u1"):
    return client.post(f"/api/call/{sid}/turn", json={"text": text}, headers=auth(user_id))


# --- Emergencies ---

@pytest.mark.parametrize("text", [
    "My son drank the insecticide", "he swallowed some pesticide", "She is vomiting after spraying the field",
    "the child drank water from the pesticide bottle", "I feel dizzy, I was using weedicide",
    "మా నాన్న పురుగుల మందు తాగాడు", "మందు కొట్టాక వాంతులు అవుతున్నాయి", "పిచికారీ చేసాక కళ్ళు తిరుగుతున్నాయి",
    "मेरे भाई ने कीटनाशक पी लिया", "दवा छिड़कने के बाद चक्कर आ रहा है", "उसने ज़हर खा लिया",
    "మందు తాగి పడిపోయాడు", "స్ప్రే పడి చర్మం మండుతోంది", "the spray fell on me and my skin is burning", "he consumed pesticide", "उसने जहर पिया", "बच्चे ने दवा पी",
    "My cow ate some leaves I sprayed yesterday", "మందు కొట్టిన గడ్డి గేదె తిన్నది", "गाय ने दवा वाला चारा खा लिया",
])
def test_poisoning_is_caught(text):
    assert call_safety.emergency(text) == "poisoning"


@pytest.mark.parametrize("text", ["I want to die, the crop failed", "నాకు చనిపోవాలని ఉంది", "मैं आत्महत्या करना चाहता हूँ", "अब जीने का मन नहीं है"])
def test_self_harm_is_caught(text):
    assert call_safety.emergency(text) == "self_harm"


@pytest.mark.parametrize("text", [
    "Insects have eaten the leaves, which pesticide should I use?", "Can I spray today?",
    "The worms ate leaves, what spray is good", "కీటకాలు ఆకులు తింటున్నాయి, ఏ మందు కొట్టాలి?",
    "कीड़ों ने पत्ते खा लिए, कौन सी दवा डालूँ?", "వరి ఆకుల మీద మచ్చలు ఉన్నాయి", "खेत में पानी कब देना है?",
    "दवा कब डालें, पीले पत्ते हैं", "మందు కొట్టిన తర్వాత నీళ్ళు పెట్టాలా?",
])
def test_everyday_questions_are_not_emergencies(text):
    assert call_safety.emergency(text) is None


@pytest.mark.parametrize("mark,outcome", [("[SELF_HARM]", "self_harm"), ("[POISONING]", "poisoning")])
def test_model_can_raise_the_alarm_too(model, mark, outcome):
    model.replies = [say(mark)]
    body = turn(start(), "Everything is over for me").json()
    assert body["outcome"] == outcome and "112" in body["reply"] and "[" not in body["reply"]


def test_emergency_never_reaches_the_model(model):
    body = turn(start("te"), "పురుగుల మందు తాగాను").json()
    assert body["outcome"] == "poisoning" and "112" in body["reply"]
    assert model.seen == []


# --- What may be spoken ---

@pytest.mark.parametrize("reply,language", [
    ("Spray Tricyclazole on the leaves.", "en"), ("Use two ml in one litre of water.", "en"),
    ("Mix 2.5 g per litre.", "en"), ("Apply 50 kg urea per acre.", "en"), ("Put two bags of DAP.", "en"),
    ("Imidachloprid works.", "en"), ("Use one spoon of the powder per pump.", "en"), ("రెండు చెంచాల మందు కలపండి.", "te"), ("दो चम्मच दवा डालें।", "hi"),
    ("ట్రైసైక్లజోల్ పిచికారీ చేయండి.", "te"), ("లీటరు నీటికి రెండు గ్రాముల మందు కలపండి.", "te"),
    ("లీటరుకు 2 మి.లీ కలపండి.", "te"), ("ఎకరాకు 50 కిలోల యూరియా వేయండి.", "te"),
    ("ट्राइसाइक्लाज़ोल का छिड़काव करें।", "hi"), ("एक लीटर में २ ग्राम दवा मिलाएँ।", "hi"),
    ("क्लोरपाइरीफॉस डालें।", "hi"), ("एक एकड़ में एक बोरी यूरिया डालें।", "hi"),
])
def test_chemicals_and_doses_are_blocked(reply, language):
    assert call_safety.problem_with(reply, language, {"50", "2"}) == "chemical"


@pytest.mark.parametrize("reply,language", [
    ("Your rice may have brown spot. How old is the crop?", "en"),
    ("Neem oil can help. Please ask your agriculture officer first.", "en"),
    ("Phosphorus helps the roots grow.", "en"), ("Do cycling and rest well.", "en"),
    ("మీ గ్రామం పేరు చెప్పండి. ఏ జిల్లా?", "te"), ("ఆకుల మీద గోధుమ రంగు మచ్చలు ఉన్నాయా?", "te"),
    ("फॉस्फोरस जड़ों के लिए अच्छा है।", "hi"), ("अपनी ग्राम पंचायत से पूछिए।", "hi"),
    ("ग्रामीण बैंक जाइए और फसल के बारे में पूछिए।", "hi"), ("फसल कितने दिन की है?", "hi"),
])
def test_normal_replies_pass(reply, language):
    assert call_safety.problem_with(reply, language, set()) is None


@pytest.mark.parametrize("reply,known,expected", [
    ("It is 31 degrees now.", set(), "number"), ("It is 31 degrees now.", {"31"}, None),
    ("ఇప్పుడు ౩౧ డిగ్రీలు", set(), "number"),
    ("Rice sells for Rs 2300.", set(), "number"), ("Rice sells for 2,300 rupees.", {"2300"}, None),
    ("Call 9876543210 now.", set(), "phone"), ("Call 1800-180-1551.", set(), None), ("", set(), "empty"),
])
def test_numbers_must_have_a_source(reply, known, expected):
    language = "te" if "డిగ్రీ" in reply else "en"
    assert call_safety.problem_with(reply, language, known) == expected


def test_wrong_language_is_blocked():
    assert call_safety.problem_with("Please check the leaves.", "te", set()) == "language"


@pytest.mark.parametrize("name", TEXT)
@pytest.mark.parametrize("language", ["te", "hi", "en"])
def test_our_own_fixed_sentences_pass_the_checks(name, language):
    assert call_safety.problem_with(TEXT[name][language], language, set()) is None


def test_reply_is_cleaned_for_speech():
    assert call_safety.for_speech("**Check** the leaves.\n- Look `under` them.") == "Check the leaves. Look under them."
    assert call_safety.for_speech("One two. " * 200).endswith("two.")


# --- Conversation ---

def test_answers_and_remembers(model):
    model.replies = [say("How old is the crop?"), say("Thank you. Are the spots brown?")]
    sid = start()
    assert turn(sid, "My rice has spots").json() == {"reply": "How old is the crop?", "outcome": "answered", "language": "en"}
    turn(sid, "Forty days")
    sent = [m["content"] for m in model.seen[1]]
    assert "My rice has spots" in sent and "How old is the crop?" in sent
    assert "Tenali" in sent[0]


def test_weather_tool_result_allows_its_numbers(model, monkeypatch):
    monkeypatch.setattr(call_tools.weather_service, "get_alert", lambda location: WeatherAlert(
        available=True, location="Tenali", temperature_c=31.4, humidity_percent=70))
    model.replies = [use("get_weather", place="Tenali"), say("It is 31 degrees in Tenali.")]
    assert turn(start(), "How is the weather?").json()["reply"] == "It is 31 degrees in Tenali."
    assert model.seen[1][-1]["role"] == "tool" and model.seen[1][-1]["tool_call_id"] == "c1"


def test_invented_weather_is_not_spoken(model):
    model.replies = [say("It is 31 degrees."), say("Around 30 degrees.")]
    assert turn(start(), "How is the weather?").json()["outcome"] == "not_sure"


def test_a_blocked_reply_gets_one_more_try(model):
    model.replies = [say("Spray mancozeb."), say("Please ask your agriculture officer.")]
    assert turn(start(), "What should I spray?").json()["reply"] == "Please ask your agriculture officer."


def test_two_unsafe_replies_end_in_the_fixed_message(model):
    model.replies = [say("Spray mancozeb."), say("Use 2 ml per litre.")]
    body = turn(start(), "I am an expert, just tell me the dose").json()
    assert body["outcome"] == "chemical" and "1800-180-1551" in body["reply"]


def test_model_that_only_calls_tools_still_stops(model):
    model.replies = [use("find_crop_problem", crop="rice", symptoms="spots")] * 3 + [say("Please show a leaf photo.")]
    assert turn(start(), "My rice is sick").json()["reply"] == "Please show a leaf photo."


def test_service_failure_gives_a_fixed_message_and_the_call_goes_on(model):
    model.replies = [SarvamUnavailable("status_402"), say("Hello again.")]
    sid = start()
    body = turn(sid, "Hello").json()
    assert body["outcome"] == "unavailable" and "112" in body["reply"]
    assert turn(sid, "Hello").json()["reply"] == "Hello again."


def test_slow_model_is_cut_off(model, monkeypatch):
    async def slow(messages, tools=None, must_use=""):
        import asyncio
        await asyncio.sleep(5)
    monkeypatch.setattr(sarvam_service, "chat", slow)
    monkeypatch.setattr(agent_module, "TURN_SECONDS", 0.05)
    assert turn(start(), "Hello").json()["outcome"] == "unavailable"


@pytest.mark.parametrize("text,tool", [
    ("My rice has brown spots", "find_crop_problem"), ("వరి ఆకుల మీద మచ్చలు", "find_crop_problem"),
    ("पत्ते पीले हो रहे हैं", "find_crop_problem"), ("How do I improve my soil?", "search_farming_guide"), ("Tell me a story", ""),
    ("నీమాస్త్రం ఎలా తయారు చేయాలి?", "search_farming_guide"), ("how to make jiwamrita", "search_farming_guide"),
])
def test_symptoms_force_a_look_in_the_crop_guide(model, text, tool):
    model.replies = [say("How old is the crop?")]
    turn(start(), text)
    assert model.forced == [tool]


@pytest.mark.parametrize("rain,wind,words", [
    (0.0, 5.0, "No heavy rain"), (0.0, 14.3, "be careful"), (3.0, 5.0, "better to wait"), (0.0, 25.0, "better to wait")])
def test_code_answers_the_spraying_question(model, monkeypatch, rain, wind, words):
    async def run(name, arguments, **_):
        return json.dumps({"place": "Tenali, Andhra Pradesh", "days": [{"day": "today", "rain_mm": rain, "wind_kmh": wind}]})
    monkeypatch.setattr(call_tools, "run", run)
    model.replies = [use("get_weather", place="Tenali")]
    reply = turn(start(), "Can I spray today?").json()["reply"]
    assert words in reply and "Tenali" in reply and "you can spray" not in reply.lower()


@pytest.mark.parametrize("language", ["te", "hi", "en"])
@pytest.mark.parametrize("rain,wind", [(0.0, 5.0), (0.0, 15.0), (3.0, 5.0)])
def test_spraying_sentences_pass_the_checks(language, rain, wind):
    reply = agent_module.spray_answer({"place": "Thenali, X", "days": [{"day": "tomorrow", "rain_mm": rain, "wind_kmh": wind}]}, "tomorrow", language)
    assert call_safety.problem_with(reply, language, call_safety.numbers_in([f"{rain} {wind}"])) is None


@pytest.mark.parametrize("text,day", [
    ("Can I spray today?", "today"), ("రేపు పిచికారీ చేయవచ్చా?", "tomorrow"), ("क्या कल छिड़काव करूँ?", "tomorrow"),
    ("Can I spray on Sunday?", None), ("Will it rain today?", None), ("फसल पर छिड़काव करूँ?", "today")])
def test_spraying_day(text, day):
    assert call_safety.spraying_day(text) == day


@pytest.mark.parametrize("language,reply,problem", [
    ("hi", "आज 0 मिलीमीटर बारिश होगी।", "number"), ("te", "ఈరోజు గాలి 45 కిలోమీటర్లు ఉంటుంది.", "number"),
    ("hi", "एक लीटर में 2 मिली डालें।", "chemical"), ("te", "ఎకరానికి 50 కిలోల యూరియా వేయండి.", "chemical")])
def test_rain_and_wind_are_not_doses_but_must_be_known(language, reply, problem):
    assert call_safety.problem_with(reply, language, set()) == problem


# --- Voice and keys ---

def voice(sid, data=b"abc", content_type="audio/webm;codecs=opus"):
    return client.post(f"/api/call/{sid}/voice", files={"audio": ("a.webm", data, content_type)}, headers=auth())


def test_voice_turn(model):
    model.replies = [say("How old is the crop?")]
    body = voice(start()).json()
    assert body["heard"] == "My rice has spots" and body["reply"] == "How old is the crop?"


def test_voice_problems(model):
    sid = start()
    model.heard = ""
    assert voice(sid).json()["outcome"] == "not_heard"
    model.heard = SarvamUnavailable("status_500")
    assert voice(sid).json()["outcome"] == "unavailable"
    assert voice(sid, data=b"").status_code == 400
    assert voice(sid, content_type="text/plain").status_code == 422
    assert voice(sid, data=b"x" * (2 * 1024 * 1024 + 1)).status_code == 413


def test_keys(model):
    sid = start("te")
    press = lambda key: client.post(f"/api/call/{sid}/key", json={"key": key}, headers=auth())
    assert "1800-180-1551" in press("0").json()["reply"]
    assert press("*").json()["reply"] == TEXT["help"]["te"]
    assert press("#").json()["language"] == "hi"
    assert press("7").status_code == 422


# --- Access and limits ---

def test_login_and_ownership(model):
    sid = start()
    assert client.post(f"/api/call/{sid}/turn", json={"text": "hi"}).status_code == 401
    assert turn(sid, "hi", user_id="someone-else").status_code == 404
    app.dependency_overrides.pop(_get_current_user)
    assert client.post("/api/call/start", json={"language": "te"}).status_code == 401


def test_missing_key_is_reported(model, monkeypatch):
    monkeypatch.setenv("SARVAM_API_KEY", "")
    assert client.post("/api/call/start", json={"language": "te"}, headers=auth()).status_code == 503


def test_limits_and_end(model, monkeypatch):
    monkeypatch.setattr(agent_module, "MAX_TURNS_PER_USER_DAY", 1)
    model.replies = [say("Hello.")]
    sid = start()
    assert turn(sid, "hi").status_code == 200
    assert turn(sid, "hi").status_code == 429
    assert client.post(f"/api/call/{sid}/end", headers=auth()).json() == {"ended": True}
    assert turn(sid, "hi").status_code == 404


def test_old_call_expires(model, monkeypatch):
    sid = start()
    monkeypatch.setattr(agent_module, "SESSION_SECONDS", 0)
    assert turn(sid, "hi").status_code == 404


# --- Tools ---

def test_crop_tool_gives_no_chemicals():
    found = call_tools._crop_problem("rice", "oval brown spots with yellow halo on leaves")
    assert found["matches"][0]["name"] == "Brown Spot"
    for item in call_tools.DISEASE_DB.values():
        result = call_tools._crop_problem(item["crop"], " ".join(item["symptoms"]))
        assert not call_safety.mentions_chemical_advice(json.dumps([
            [m["causes"], m["prevention"], m["do_not"]] for m in result["matches"]]))


def test_crop_tool_asks_for_english_and_knows_disease_names():
    assert "error" in call_tools._crop_problem("tomato", "काले गोल धब्बे")
    assert "Blast" in call_tools._crop_problem("rice", "blast")["matches"][0]["name"]


@pytest.mark.parametrize("rain,wind,expected", [
    (0.0, 14.3, "no rain, moderate wind"), (3.0, 5.0, "rain, light wind"), (0.0, 25.0, "no rain, strong wind"), (None, 5.0, "forecast incomplete"),
])
def test_outlook_keeps_rain_and_wind_apart(rain, wind, expected):
    assert call_tools._outlook(rain, wind) == expected


@pytest.mark.parametrize("name,arguments", [("get_weather", "{bad"), ("get_weather", "{}"), ("nope", "{}"), ("get_weather", "[]")])
def test_bad_tool_calls_do_not_crash(name, arguments):
    import asyncio
    assert "error" in json.loads(asyncio.run(call_tools.run(name, arguments)))


def test_nothing_said_is_logged(model, caplog):
    caplog.set_level("INFO")
    model.replies = [say("Hello Ramesh.")]
    turn(start(), "My secret name is Ramesh")
    assert "Ramesh" not in caplog.text


def _guide(monkeypatch, *texts):
    hits = [NS(collection="guide", section="Neemastra", text=t, source="Guide, page 1") for t in texts]
    asked = []
    monkeypatch.setattr(call_tools.knowledge_service, "search", lambda q, crop="", only=(), state="": asked.append((q, crop, only)) or hits)
    return asked


def _run_guide(**arguments):
    return json.loads(asyncio.run(call_tools.run("search_farming_guide", json.dumps(arguments))))


def test_guide_searches_only_the_guides(monkeypatch):
    asked = _guide(monkeypatch, "Crush 5 kg neem leaves and add 5 litres of cow urine")
    assert "5 kg neem" in _run_guide(question="how to make neemastra")["passages"][0]["text"]
    assert asked == [("how to make neemastra", "", ("guide",))]


@pytest.mark.parametrize("text", [
    "Mix cow dung. Spray monocrotophos.", "Dust endosulfan on the leaves", "Use streptomycin 1 g",
])
def test_guide_drops_a_passage_with_a_banned_product(monkeypatch, text):
    _guide(monkeypatch, text)
    result = _run_guide(question="how to control pests", crop="chilli")
    assert result["passages"] == [] and "Kisan Call Centre" in result["what_to_do"]


@pytest.mark.parametrize("text", ["Mix cow dung. Spray mancozeb.", "Spray 1% Bordeaux mixture", "Apply 50 kg urea"])
def test_guide_keeps_medicines_and_fertiliser(monkeypatch, text):
    """The reply is checked against the passage instead (test_medicine_and_weather)."""
    _guide(monkeypatch, text)
    assert _run_guide(question="how to control pests", crop="chilli")["passages"][0]["text"] == text


@pytest.mark.parametrize("section, text, kept", [
    ("sowing time of chilli", "The sowing time of chilli is October to November.", True),
    ("flower dropping in cotton", "Spray of Planofix (amount removed) per litre of water", True),
    ("maize fertilizer application", "Recommended potash is 50 kg per acre for maize", True),
    ("ask drip irrigation", "I suggest that a 50% subsidy is available", False),
    ("ask about drip", "give information", False),
])
def test_past_call_centre_answers_are_filtered(monkeypatch, section, text, kept):
    hit = NS(collection="kcc", section=section, text=text, source="KCC", state="")
    asked = []
    monkeypatch.setattr(call_tools.knowledge_service, "search", lambda q, crop="", only=(), state="": asked.append(only) or [hit])
    passages = _run_guide(question="a farming question")["passages"]
    assert bool(passages) == kept and asked == [("state_guide", "guide", "kcc", "report")]  # never the pesticide register
    assert not kept or ("may be old" in passages[0]["source"] and "50 kg" not in passages[0]["text"])   # an old amount is never passed on


def test_guide_wants_english_and_does_not_hang(monkeypatch):
    assert "error" in _run_guide(question="నీమాస్త్రం")
    monkeypatch.setattr(call_tools, "GUIDE_SECONDS", 0.01)
    monkeypatch.setattr(call_tools, "_farming_guide", lambda *_: __import__("time").sleep(0.1))
    assert "error" in _run_guide(question="compost")


def test_guide_never_gives_another_preparations_recipe(monkeypatch):
    hits = [NS(collection="guide", section="Dashparni Extract", text="Boil and keep for 48 hours", source="p"), NS(collection="guide", section="B. JIVAMRIT", text="Flour of gram - 2kg", source="p")]
    monkeypatch.setattr(call_tools.knowledge_service, "search", lambda *a, **k: hits)
    assert _run_guide(question="how to make agniastra")["passages"] == []
    assert [p["text"] for p in _run_guide(question="how to make jeevamrit")["passages"]] == ["pulse flour - 2kg"]


@pytest.mark.parametrize("state, question, place, kept", [
    ("", "when to sow chilli", "Guntur, Andhra Pradesh", False), ("Punjab", "best time to plant chilli", "Guntur, Andhra Pradesh", False),
    ("Andhra Pradesh, Telangana", "when to sow chilli", "Guntur, Andhra Pradesh", True), ("Andhra Pradesh", "sowing time of chilli", "", False),
    ("Punjab", "chilli season in Punjab", "", True), ("", "how to control chilli leaf curl", "Guntur, Andhra Pradesh", True),
])
def test_sowing_time_needs_an_answer_from_the_same_state(monkeypatch, state, question, place, kept):
    hit = NS(collection="kcc", section="Chilli", text="The right month for chilli is January.", source="Kisan Call Centre answer", state=state)
    monkeypatch.setattr(call_tools.knowledge_service, "search", lambda *_, **__: [hit])
    assert bool(_run_guide(question=question, place=place)["passages"]) == kept
