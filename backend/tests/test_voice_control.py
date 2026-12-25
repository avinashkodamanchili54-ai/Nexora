"""Voice mode leaves the microphone open, so ordinary talk must never pass for permission to save something."""
import pytest
from fastapi.testclient import TestClient

from app.main import app
from app.routers import voice
from app.routers.auth import _get_current_user
from app.services.web_agent_service import _yes_or_no, needs_photo


@pytest.mark.parametrize("said", [
    "నాకు సలహా కావాలి", "मुझे सब्जी की जानकारी दो", "the leaves are broken", "is that right for my field",
    "சரியா என்று தெரியவில்லை", "I know it now", "save water in summer season please", ""])
def test_ordinary_talk_is_not_an_answer(said):
    assert _yes_or_no(said) is None


@pytest.mark.parametrize("said", [
    "yes", "Yes, save it now", "ok", "do it", "అవును", "అవునండి", "సరే", "हाँ जी", "ठीक है", "सही है", "ஆமாம்", "சரி", "ಹೌದು", "ಸರಿ"])
def test_a_clear_yes(said):
    assert _yes_or_no(said) == "yes"


@pytest.mark.parametrize("said", ["no", "don’t save", "yes no wait", "వద్దు", "వద్దండి", "नहीं", "இல்லை", "வேண்டாம்", "ಬೇಡ"])
def test_a_no_wins(said):
    assert _yes_or_no(said) == "no"


@pytest.mark.parametrize("said", ["upload", "open the gallery", "గ్యాలరీ తెరువు", "अपलोड करो", "ಅಪ್‌ಲೋಡ್ ಮಾಡಿ"])
def test_asking_to_upload_opens_the_photo_card(said):
    assert needs_photo(said)


def test_speech_to_text_needs_a_login_and_a_sensible_recording(monkeypatch):
    client = TestClient(app)
    sound = {"audio": ("voice.webm", b"abc", "audio/webm")}
    assert client.post("/api/voice/stt", files=sound, data={"language": "te"}).status_code == 401
    monkeypatch.setitem(app.dependency_overrides, _get_current_user, lambda: {"user_id": "u"})
    monkeypatch.setattr(voice.llm_service, "transcribe_audio", lambda *a: "నా పంట")
    assert client.post("/api/voice/stt", files=sound, data={"language": "te"}).json()["transcript"] == "నా పంట"
    assert client.post("/api/voice/stt", files=sound, data={"language": "xx"}).status_code == 422
    monkeypatch.setattr(voice, "MAX_AUDIO_BYTES", 2)
    assert client.post("/api/voice/stt", files=sound, data={"language": "te"}).status_code == 413


@pytest.mark.parametrize("said", [
    "వరిలో అగ్గి తెగులు రాకుండా ఏం చేయాలి?", "మిరపలో ఆకు ముడత వచ్చింది ఏం చేయాలి", "What should I do for leaf curl in chilli",
    "मिर्च में पत्ती मुड़ने पर क्या करें", "How can I avoid brown spots on rice"])
def test_a_named_problem_is_answered_from_the_guides(said):
    assert not needs_photo(said)


@pytest.mark.parametrize("said", ["నా వరి ఆకులపై గోధుమ మచ్చలు వచ్చాయి", "my leaves have brown spots", "check my crop for blast"])
def test_an_unnamed_problem_still_gets_the_camera(said):
    assert needs_photo(said)


def test_gemini_accepts_a_tool_call_that_sarvam_made():
    from app.services.gemini_agent import NOT_MINE, _contents
    call = {"id": "x", "type": "function", "function": {"name": "search_farming_guide", "arguments": "{}"}}
    parts = _contents([{"role": "assistant", "content": "", "tool_calls": [call, call]}])[0]["parts"]
    assert parts[0]["thoughtSignature"] == NOT_MINE and "thoughtSignature" not in parts[1]
    own = _contents([{"role": "assistant", "content": "", "tool_calls": [{**call, "thought_signature": "real"}]}])[0]["parts"]
    assert own[0]["thoughtSignature"] == "real"


def test_phone_tools_are_real_and_never_offered_twice(monkeypatch):
    from app.services.call_agent_service import CallAgentService
    from app.services.call_tools import TOOLS
    monkeypatch.setenv("PHONE_ACCOUNT_TOOLS", "off")
    assert CallAgentService._phone_tools() == []
    monkeypatch.delenv("PHONE_ACCOUNT_TOOLS")
    names = [t["function"]["name"] for t in [*TOOLS, *CallAgentService._phone_tools()]]
    assert len(names) == len(set(names)) > len(TOOLS)


def test_a_named_problem_missing_from_the_list_is_looked_up_in_the_guides(monkeypatch):
    import asyncio
    import json
    from app.services import call_tools
    asked = []
    monkeypatch.setattr(call_tools, "_farming_guide", lambda q, crop, place="": asked.append(q) or {"passages": [{"text": "Remove affected plants."}]})

    def look(symptoms):
        return json.loads(asyncio.run(call_tools.run("find_crop_problem", json.dumps({"crop": "chilli", "symptoms": symptoms}))))

    assert look("leaf curl")["passages"]
    assert look("strange purple dust everywhere")["matches"] == [] and len(asked) == 1   # symptoms alone are not looked up
