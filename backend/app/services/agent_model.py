"""Which AI answers the web agent. Gemini is free, so it goes first. When it fails, or is slow, Sarvam is asked too and
the first answer wins. Sarvam credits are limited, so it is never asked when Gemini answers in time.

Set WEB_AGENT_MODEL=sarvam to ask Sarvam first.
"""
import asyncio
import logging
import os
from types import SimpleNamespace
from typing import List, Optional

from app.services import gemini_agent
from app.services.gemini_agent import AgentMessage, FunctionCall, ModelUnavailable, ToolCall
from app.services.sarvam_service import SarvamUnavailable, sarvam_service

log = logging.getLogger("web_agent")
PATIENCE = 3.0  # seconds the first model has to itself


def _plain(message: dict) -> dict:
    """The same message without the fields only Gemini knows."""
    out = {k: v for k, v in message.items() if k in ("role", "content", "tool_call_id", "tool_calls")}
    if "tool_calls" in out:
        out["tool_calls"] = [{k: c[k] for k in ("id", "type", "function")} for c in out["tool_calls"]]
    return out


async def _sarvam(system: str, messages: List[dict], tools, must_use: str) -> AgentMessage:
    try:
        found = await sarvam_service.chat([{"role": "system", "content": system}, *map(_plain, messages)], tools, must_use)
    except SarvamUnavailable as exc:
        raise ModelUnavailable(str(exc)) from exc
    return AgentMessage(content=found.content or "", tool_calls=[
        ToolCall(id=c.id, function=FunctionCall(name=c.function.name, arguments=c.function.arguments or "{}"))
        for c in found.tool_calls or []])


def _order() -> list:
    ready = [SimpleNamespace(name="gemini", ask=gemini_agent.chat, on=gemini_agent.is_configured()),
             SimpleNamespace(name="sarvam", ask=_sarvam, on=sarvam_service.is_configured())]
    if os.getenv("WEB_AGENT_MODEL", "").strip().lower() == "sarvam":
        ready.reverse()
    return [m for m in ready if m.on]


async def chat(system: str, messages: List[dict], tools: Optional[List[dict]] = None, must_use: str = "") -> AgentMessage:
    models, running, reason = _order(), {}, "not_configured"
    try:
        while models or running:
            if models:
                model = models.pop(0)
                running[asyncio.ensure_future(model.ask(system, messages, tools, must_use))] = model.name
            done, _ = await asyncio.wait(running, timeout=PATIENCE if models else None, return_when=asyncio.FIRST_COMPLETED)
            for task in done:
                name = running.pop(task)
                try:
                    answer = task.result()
                    log.info("answered model=%s", name)
                    return answer
                except ModelUnavailable as exc:
                    reason = str(exc)
                    log.warning("no answer model=%s reason=%s", name, reason)
        raise ModelUnavailable(reason)
    finally:
        for task in running:
            task.cancel()
