"""The tool registry's rules, checked as rules rather than trusted to the prompt."""
import asyncio
import json
import re

import pytest

from app.services import agent_tools
from app.services.agent_tools import REGISTRY, Context
from app.services.gemini_agent import _declarations

DOSE = re.compile(r"\d+(\.\d+)?\s?(ml|l|g|kg|gm|ppm|litre|liter)\b", re.I)


def test_every_tool_converts_to_a_declaration_the_model_accepts():
    """A schema the provider rejects takes the whole turn down, so every one is converted here."""
    declarations = _declarations([t.schema() for t in REGISTRY.values()])
    assert len(declarations) == len(REGISTRY)
    for d in declarations:
        assert d["name"] and d["description"]
        params = d.get("parameters")
        if params is not None:
            # Gemini rejects an object schema with no properties.
            assert params["properties"], d["name"]
            for required in params.get("required", []):
                assert required in params["properties"], (d["name"], required)


def test_every_write_asks_first():
    """A tool that changes a farmer's records must carry the sentence they have to agree to."""
    for tool in REGISTRY.values():
        if tool.writes:
            assert tool.confirm.strip().endswith("?"), tool.name


def test_no_read_tool_pretends_to_ask():
    for tool in REGISTRY.values():
        if not tool.writes:
            assert not tool.confirm, tool.name


def test_a_confirmation_never_shows_a_blank():
    """Every placeholder is filled, so a farmer is never asked to approve a half-empty sentence."""
    for tool in REGISTRY.values():
        if not tool.writes:
            continue
        question = agent_tools.confirmation_for(tool, {})
        assert "{" not in question and "}" not in question, tool.name
        assert "not given" in question or not agent_tools._placeholders(tool.confirm), tool.name


def test_the_camera_and_the_pages_are_not_offered_on_a_phone_call():
    """There is no camera and no screen on a call, so offering either would be a dead end."""
    for name in ("start_leaf_scan", "open_page", "get_field_health"):
        assert agent_tools.get(name, "phone") is None, name
        assert agent_tools.get(name, "web") is not None, name


def test_there_is_no_way_to_delete_anything():
    """Deletion stays a button the farmer presses. A misheard word must not destroy records."""
    for tool in REGISTRY.values():
        assert "delete" not in tool.name and "clear" not in tool.name
        assert "remove" not in tool.name


def test_guidance_carries_no_dose(monkeypatch):
    """The disease advice a tool returns is already stripped of unsourced doses; this holds it so."""
    result = agent_tools.REGISTRY["get_disease_guidance"].handler(
        Context(user_id="x"), {"disease": "brown_spot"})
    advice = " ".join(result.get("organic_controls", []) + result.get("preventions", []))
    assert not DOSE.search(advice), advice


def test_an_unknown_disease_is_not_guessed():
    result = agent_tools.REGISTRY["get_disease_guidance"].handler(
        Context(user_id="x"), {"disease": "not_a_real_disease_xyz"})
    assert "error" in result


def test_a_broken_tool_becomes_an_error_not_a_crash():
    """A tool that raises must not end the conversation; the model is told and carries on.

    The message is deliberately not the exception's own text: that can carry a connection string
    or a row of someone's data, and it would be read aloud to the farmer.
    """
    def explode(ctx, args):
        raise RuntimeError("boom")

    tool = agent_tools.Tool(name="explodes", description="d", parameters={"type": "object",
                            "properties": {}}, handler=explode)
    result = asyncio.run(agent_tools.run(tool, Context(user_id="x"), {}))
    assert "error" in result and "boom" not in json.dumps(result)


def test_a_page_the_app_does_not_have_is_refused():
    result = agent_tools.REGISTRY["open_page"].handler(Context(user_id="x"), {"page": "bank"})
    assert "error" in result and "pages" in result


def test_opening_the_camera_does_not_announce_a_diagnosis():
    """The photo has not been taken yet, so nothing about a disease may be said at this point."""
    result = agent_tools.REGISTRY["start_leaf_scan"].handler(Context(user_id="x"), {})
    assert result["opening"] == "camera"
    assert "do not say what the disease is" in result["note"].lower()
