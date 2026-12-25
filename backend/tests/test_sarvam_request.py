"""What we actually send to Sarvam, captured before it leaves. No network and no real key."""

import asyncio
import json

import httpx
import pytest
from sarvamai import AsyncSarvamAI

from app.services.call_tools import TOOLS
from app.services.sarvam_service import SarvamService, SarvamUnavailable


def service_answering(monkeypatch, status, body, sent):
    def handler(request):
        sent.append(request)
        return httpx.Response(status, json=body)

    monkeypatch.setenv("SARVAM_API_KEY", "test-only")
    service = SarvamService()
    service._client = AsyncSarvamAI(
        api_subscription_key="test-only", httpx_client=httpx.AsyncClient(transport=httpx.MockTransport(handler))
    )
    return service


def test_chat_request_and_tool_reply(monkeypatch):
    sent = []
    body = {"id": "1", "object": "chat.completion", "created": 1, "model": "sarvam-105b", "choices": [{
        "index": 0, "finish_reason": "tool_calls", "message": {"role": "assistant", "content": None, "tool_calls": [
            {"id": "c1", "type": "function", "function": {"name": "get_weather", "arguments": "{\"place\": \"Tenali\"}"}}]}}]}
    service = service_answering(monkeypatch, 200, body, sent)
    message = asyncio.run(service.chat([{"role": "user", "content": "weather?"}], TOOLS))
    assert message.tool_calls[0].function.name == "get_weather"
    data = json.loads(sent[0].content)
    assert sent[0].url.host == "api.sarvam.ai" and sent[0].url.path == "/v1/chat/completions"
    assert data["reasoning_effort"] is None and data["max_tokens"] == 500 and len(data["tools"]) == len(TOOLS)


def test_speech_request(monkeypatch):
    sent = []
    service = service_answering(monkeypatch, 200, {"request_id": "1", "transcript": " నమస్తే ", "language_code": "te-IN"}, sent)
    assert asyncio.run(service.transcribe(b"abc", "audio/webm", "te")) == "నమస్తే"
    assert b"unknown" in sent[-1].content and b"saaras:v4" in sent[-1].content and b"audio/webm" in sent[-1].content


@pytest.mark.parametrize("status", [402, 403, 422])
def test_errors_become_one_kind(monkeypatch, status):
    service = service_answering(monkeypatch, status, {"error": {"message": "x", "code": "y"}}, [])
    with pytest.raises(SarvamUnavailable):
        asyncio.run(service.chat([{"role": "user", "content": "hi"}]))


def test_no_key_means_no_request(monkeypatch):
    monkeypatch.setenv("SARVAM_API_KEY", "")
    with pytest.raises(SarvamUnavailable):
        asyncio.run(SarvamService().chat([{"role": "user", "content": "hi"}]))
