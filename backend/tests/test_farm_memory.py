"""The farm's long record, and the two tools that read it.

Kept deliberately small: the behaviours that would hurt a farmer if they broke are that a lost
note never costs an answer, that the agent cannot write to its own memory, and that the weather
tool never turns into a forecast.
"""
import asyncio
from dataclasses import replace

from app.data import memory_store
from app.services import evidence_service
from app.services.agent_tools import REGISTRY, Context, run


def _call(name, args=None):
    return asyncio.run(run(REGISTRY[name], Context(user_id="u-mem", phone=""), args or {}))


def test_a_note_that_cannot_be_written_never_raises(monkeypatch):
    """A farmer must still get their answer when the database is down."""
    def down(*a, **k):
        raise memory_store.store.DatabaseUnavailable("down")
    monkeypatch.setattr(memory_store.store, "database", down)
    memory_store.remember("u", "disease", "Rice Blast", "found")   # must not raise
    monkeypatch.setattr(memory_store, "_given_up", False)


def test_only_known_kinds_are_kept(monkeypatch):
    written = []
    monkeypatch.setattr(memory_store, "_optional_write", lambda *a: written.append(1))
    memory_store.remember("u", "invented_kind", "x", "y")
    memory_store.remember("u", "disease", "Rice Blast", "found")
    assert len(written) == 1


def test_recall_refuses_a_kind_it_does_not_know():
    assert memory_store.recall("u", "invented_kind") == []


def test_the_agent_cannot_write_to_its_own_memory():
    """Recall is read-only. An agent that could add to its memory could remember a thing it made up."""
    assert REGISTRY["recall_farm_history"].writes is False
    assert not any(t.writes and "memory" in t.name for t in REGISTRY.values())


def test_recall_says_so_when_nothing_is_known(monkeypatch):
    monkeypatch.setattr(memory_store, "recall", lambda *a, **k: [])
    out = _call("recall_farm_history")
    assert out["anything_known"] is False
    assert "do not invent" in out["what_to_do"]


def test_recall_reads_every_kind_at_once(monkeypatch):
    asked = []
    def fake(user_id, kind, limit):
        asked.append(kind)
        return [{"subject": "Rice Blast", "detail": "found", "field_id": None,
                 "created_at": "2026-12-01T00:00:00Z"}] if kind == "disease" else []
    monkeypatch.setattr(memory_store, "recall", fake)
    out = _call("recall_farm_history")
    assert sorted(asked) == sorted(memory_store.KINDS)      # all four, one pass
    assert out["remembered"]["disease"][0]["when"] == "2026-12-01"


def test_weather_tool_asks_for_a_field_rather_than_guessing(monkeypatch):
    monkeypatch.setattr("app.services.agent_tools._where", lambda ctx: (None, None, ""))
    out = _call("weather_against_normal")
    assert out["known"] is False and "save their field" in out["what_to_do"]


def test_weather_tool_compares_measured_days_and_never_forecasts(monkeypatch):
    monkeypatch.setattr("app.services.agent_tools._where", lambda ctx: (16.3, 80.4, "Guntur plot"))
    monkeypatch.setattr(evidence_service, "climate", lambda *a, **k: {
        "days": 14, "years": 10,
        "recent": {"temp_c": 28.0, "humidity_percent": 85.0, "rain_mm": 60.0},
        "usual": {"temp_c": 26.0, "humidity_percent": 74.0, "rain_mm": 20.0}})
    out = _call("weather_against_normal")
    assert out["known"] is True
    assert out["wetter_than_usual"] is True and out["muggier_than_usual"] is True
    assert "not a forecast" in out["what_to_do"]
    assert not any(k.startswith(("forecast", "predicted", "will_")) for k in out)


def test_weather_tool_stays_quiet_when_the_record_does_not_come(monkeypatch):
    monkeypatch.setattr("app.services.agent_tools._where", lambda ctx: (16.3, 80.4, "plot"))
    monkeypatch.setattr(evidence_service, "climate", lambda *a, **k: None)
    out = _call("weather_against_normal")
    assert out["known"] is False and "do not estimate" in out["what_to_do"]


# --- the gaps that were open: write coverage, the transcript, synthesis -------------------

def test_a_tool_result_becomes_a_note(monkeypatch):
    """run() is the one place every agent tool call passes through, web and phone alike."""
    from app.services import agent_tools
    kept = []
    monkeypatch.setattr(agent_tools.memory_store, "remember",
                        lambda *a, **k: kept.append((a[1], a[2])))
    tool = replace(REGISTRY["get_disease_guidance"],
                   handler=lambda ctx, args: {"name": "Rice Blast", "severity": "high"})
    asyncio.run(run(tool, Context(user_id="u", phone=""), {}))
    assert kept == [("disease", "Rice Blast")]


def test_a_failed_tool_is_not_remembered(monkeypatch):
    from app.services import agent_tools
    kept = []
    monkeypatch.setattr(agent_tools.memory_store, "remember", lambda *a, **k: kept.append(a))
    tool = replace(REGISTRY["get_disease_guidance"], handler=lambda ctx, args: {"error": "no guidance"})
    asyncio.run(run(tool, Context(user_id="u", phone=""), {}))
    assert kept == []


def test_remembering_never_breaks_the_tool(monkeypatch):
    from app.services import agent_tools
    def boom(*a, **k):
        raise RuntimeError("note store on fire")
    monkeypatch.setattr(agent_tools.memory_store, "remember", boom)
    tool = replace(REGISTRY["get_disease_guidance"], handler=lambda ctx, args: {"name": "Rice Blast"})
    out = asyncio.run(run(tool, Context(user_id="u", phone=""), {}))
    assert out["name"] == "Rice Blast"        # the farmer still gets their answer


def test_the_transcript_keeps_both_sides(monkeypatch):
    from app.data import chat_store
    said = []
    monkeypatch.setattr(chat_store, "_optional_write", lambda *a: said.append(1))
    chat_store.save_turn("u", "s1", "user", "my leaves are yellow")
    chat_store.save_turn("u", "s1", "assistant", "when did that start?")
    chat_store.save_turn("u", "s1", "system", "ignored")      # not a side of the conversation
    chat_store.save_turn("u", "s1", "user", "")               # nothing said
    assert len(said) == 2


def test_model_text_is_never_stored_as_a_fact():
    """farm_notes is evidence; what the model said belongs in the transcript."""
    assert "answer" not in memory_store.KINDS


def test_the_agent_is_told_to_join_history_and_weather():
    from app.services import web_agent_service
    prompt = web_agent_service.SYSTEM if hasattr(web_agent_service, "SYSTEM") else ""
    if not prompt:
        import inspect
        prompt = inspect.getsource(web_agent_service)
    assert "recall_farm_history and" in prompt
    assert "weather_against_normal" in prompt
    assert "never" in prompt and "change which disease was found" in prompt
