"""Gemini with tools, in the shape the agent loop already understands.

call_agent_service talks to a model through sarvam_service.chat, which returns a message carrying
`.content` and `.tool_calls`. This module gives Gemini the same shape, so one agent loop can drive
either provider and the phone agent keeps working untouched.

It lives beside llm_service rather than inside it because llm_service is synchronous urllib, and an
agent turn makes several model calls in a row while a farmer waits. Blocking the event loop for all
of them would stall every other request on the server.
"""

import asyncio
import json
import logging
import uuid
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from typing import Dict, List, Optional

import httpx

from app.config import GEMINI_API_KEY, GEMINI_MODEL

log = logging.getLogger("agent")

# Google's own marker for a tool call that Gemini did not make. When Sarvam asked for the tool there is no signature,
# and without this Gemini refuses the rest of the conversation.
NOT_MINE = "skip_thought_signature_validator"

ENDPOINT = "https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
# Tried in order. The first name is whatever the project configured; the rest are fallbacks for
# when a model is retired, which Google does without notice on the free tier.
MODELS = (GEMINI_MODEL, "gemini-flash-lite-latest", "gemini-2.5-flash-lite", "gemini-flash-latest")
TIMEOUT = 15.0


class ModelUnavailable(Exception):
    """The model could not answer. The caller must fall back to a fixed message."""


@dataclass
class FunctionCall:
    name: str
    arguments: str          # JSON text, as the OpenAI-shaped loop expects


@dataclass
class ToolCall:
    id: str
    function: FunctionCall
    type: str = "function"
    # Gemini 2.5 signs each function call it makes and refuses the next request unless the exact
    # signature comes back with it ("Function call is missing a thought_signature"). It is opaque,
    # so it is carried through untouched rather than interpreted.
    thought_signature: str = ""


@dataclass
class AgentMessage:
    content: str = ""
    tool_calls: List[ToolCall] = field(default_factory=list)


def _declarations(tools: List[dict]) -> List[dict]:
    """OpenAI function schemas -> Gemini functionDeclarations."""
    out = []
    for tool in tools:
        fn = tool["function"]
        declaration = {"name": fn["name"], "description": fn["description"]}
        params = fn.get("parameters") or {}
        # Gemini rejects an object schema with no properties, so a no-argument tool sends none.
        if params.get("properties"):
            declaration["parameters"] = {
                "type": "object",
                "properties": {
                    name: {k: v for k, v in spec.items() if k in ("type", "description", "enum")}
                    for name, spec in params["properties"].items()
                },
                **({"required": params["required"]} if params.get("required") else {}),
            }
        out.append(declaration)
    return out


def _contents(messages: List[dict]) -> List[dict]:
    """The agent's message list -> Gemini contents.

    Gemini has no 'tool' role: a tool result is a functionResponse part sent back as the user.
    """
    contents: List[dict] = []
    for message in messages:
        role = message.get("role")
        if role == "tool":
            try:
                payload = json.loads(message.get("content") or "{}")
            except ValueError:
                payload = {"result": message.get("content") or ""}
            if not isinstance(payload, dict):
                payload = {"result": payload}
            contents.append({"role": "user", "parts": [{"functionResponse": {
                "name": message.get("name") or "tool", "response": payload}}]})
        elif role == "assistant":
            parts = []
            if message.get("content"):
                parts.append({"text": message["content"]})
            for call in message.get("tool_calls") or []:
                if isinstance(call, dict):
                    fn = call["function"]
                    signature = call.get("thought_signature") or ""
                    call_id = call.get("id") or ""
                else:
                    fn = {"name": call.function.name, "arguments": call.function.arguments}
                    signature = call.thought_signature
                    call_id = call.id
                try:
                    args = json.loads(fn.get("arguments") or "{}")
                except ValueError:
                    args = {}
                part = {"functionCall": {"name": fn["name"], "args": args}}
                if call_id.startswith("call_1") or call_id.isdigit():
                    part["functionCall"]["id"] = call_id
                if signature or not any("functionCall" in p for p in parts):   # Gemini signs only the first of several calls
                    part["thoughtSignature"] = signature or NOT_MINE
                parts.append(part)
            if parts:
                contents.append({"role": "model", "parts": parts})
        elif message.get("content"):
            contents.append({"role": "user", "parts": [{"text": message["content"]}]})
    return contents


def _read(data: dict) -> AgentMessage:
    candidates = data.get("candidates") or []
    if not candidates:
        raise ModelUnavailable("empty_response")
    parts = candidates[0].get("content", {}).get("parts", []) or []
    text = "".join(p.get("text", "") for p in parts).strip()
    calls = [
        ToolCall(
            # Gemini's own id where it gives one, so a result is matched to the call it answers.
            id=p["functionCall"].get("id") or f"call_{uuid.uuid4().hex[:8]}",
            function=FunctionCall(name=p["functionCall"].get("name", ""),
                                  arguments=json.dumps(p["functionCall"].get("args") or {})),
            thought_signature=p.get("thoughtSignature", ""),
        )
        for p in parts if p.get("functionCall")
    ]
    return AgentMessage(content=text, tool_calls=calls)


def is_configured() -> bool:
    return bool(GEMINI_API_KEY)


_clients: Dict[int, httpx.AsyncClient] = {}


@asynccontextmanager
async def _connection():
    """One open connection per event loop. A new one for every call costs the farmer about half a second."""
    loop = asyncio.get_running_loop()
    client = _clients.get(id(loop))
    if client is None or client.is_closed or getattr(client, "loop", None) is not loop:
        _clients.clear()
        client = _clients[id(loop)] = httpx.AsyncClient(timeout=TIMEOUT)
        client.loop = loop
    yield client


async def chat(
    system: str,
    messages: List[dict],
    tools: Optional[List[dict]] = None,
    must_use: str = "",
) -> AgentMessage:
    """One model turn. `must_use` forces a particular tool, as the phone agent's first step does."""
    if not GEMINI_API_KEY:
        raise ModelUnavailable("not_configured")

    payload: Dict = {
        "systemInstruction": {"parts": [{"text": system}]},
        "contents": _contents(messages),
        "generationConfig": {"temperature": 0.3, "maxOutputTokens": 500},
    }
    if tools:
        payload["tools"] = [{"functionDeclarations": _declarations(tools)}]
        config: Dict = {"mode": "ANY" if must_use else "AUTO"}
        if must_use:
            config["allowedFunctionNames"] = [must_use]
        payload["toolConfig"] = {"functionCallingConfig": config}

    last = "no_model"
    async with _connection() as client:
        for model in dict.fromkeys(m for m in MODELS if m):
            try:
                response = await client.post(
                    ENDPOINT.format(model=model),
                    params={"key": GEMINI_API_KEY},
                    json=payload,
                )
            except httpx.HTTPError as exc:
                last = type(exc).__name__
                continue
            if response.status_code == 429:
                # Free-tier rate limit. Another model name will not help, so stop here and let the
                # caller say so rather than hammering the rest of the list.
                log.warning("gemini rate limited model=%s", model)
                raise ModelUnavailable("rate_limited")
            if response.status_code >= 400:
                try:
                    why = str(response.json()["error"]["message"])[:160]
                except (ValueError, KeyError, TypeError):
                    why = ""
                log.warning("gemini failed model=%s status=%s why=%s", model, response.status_code, why)
                last = f"status_{response.status_code}"
                continue
            try:
                return _read(response.json())
            except (ValueError, ModelUnavailable) as exc:
                last = type(exc).__name__
                continue
    raise ModelUnavailable(last)
