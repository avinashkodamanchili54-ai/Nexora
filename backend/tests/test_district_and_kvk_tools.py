"""The two tools a farmer can reach without a photo: who to ask, and what the district has done.

The second one guards a decision as much as a behaviour. A model was trained on this data and
did not beat a three-year-average baseline, so these tools must never return a forecast - only
what past harvests recorded.
"""
import asyncio

import pytest

from app.services import district_history
from app.services.agent_tools import REGISTRY, Context, run


def _call(name, args=None, **ctx_kw):
    ctx = Context(user_id="u-test", phone="", language="en", **ctx_kw)
    return asyncio.run(run(REGISTRY[name], ctx, args or {}))


# --- district rice history ---------------------------------------------------------------

def test_known_district_reports_measured_history():
    out = district_history.summary("Guntur", "Andhra Pradesh")
    assert out["known"] is True
    assert out["state"] == "Andhra Pradesh"
    assert out["seasons_measured"] > 10
    assert 0 <= out["bad_season_rate_percent"] <= 100
    assert out["average_yield_kg_per_hectare"] > 0


def test_history_never_claims_to_be_a_forecast():
    out = district_history.summary("Guntur", "Andhra Pradesh")
    assert out["this_is_history_not_a_forecast"] is True
    # No key may promise anything about a season still to come.
    assert not any(k.startswith(("predicted", "forecast", "expected", "will_"))
                   for k in out), out.keys()
    assert "never as what will happen" in out["what_to_do"]


def test_unknown_district_says_so_rather_than_guessing():
    out = district_history.summary("Nowhere At All")
    assert out["known"] is False
    assert "do not guess" in out["what_to_do"]


def test_ambiguous_district_without_a_state_is_refused():
    """A district name shared by two states must not silently resolve to one of them."""
    rows = district_history._loaded()["districts"]
    names = [k.split("|", 1)[1] for k in rows]
    shared = next((n for n in names if names.count(n) > 1), "")
    if not shared:
        pytest.skip("no district name is shared across states in this build")
    assert district_history.for_district(shared) is None


def test_tool_without_a_district_asks_instead_of_inventing_one():
    out = _call("district_rice_history")
    assert out["known"] is False
    assert "Ask which district" in out["what_to_do"]


def test_tool_reads_the_district_from_its_arguments():
    out = _call("district_rice_history", {"district": "Guntur", "state": "Andhra Pradesh"})
    assert out["known"] is True and out["district"] == "Guntur"


def test_every_district_record_is_internally_consistent():
    for key, row in district_history._loaded()["districts"].items():
        assert row["bad_seasons"] <= row["seasons_measured"], key
        assert 0 <= row["bad_season_rate"] <= 1, key
        assert row["years"][0] <= row["worst_year"] <= row["years"][1], key
        assert row["average_yield_kg_ha"] > 0, key


# --- where is my KVK ---------------------------------------------------------------------

def test_kvk_tool_finds_a_centre_for_a_named_district():
    out = _call("where_is_my_kvk", {"district": "Guntur", "state": "Andhra Pradesh"})
    assert out["found"] is True
    assert out["district"].lower() == "guntur"
    assert out["address"]
    assert out["call_centre"]["number"]


def test_kvk_tool_never_offers_a_phone_number_it_does_not_have():
    """ICAR's tables carry no per-centre number. Inventing one sends a farmer to a dead line."""
    out = _call("where_is_my_kvk", {"district": "Guntur", "state": "Andhra Pradesh"})
    assert "phone" not in out


def test_kvk_tool_falls_back_to_the_call_centre_when_the_district_is_unknown():
    out = _call("where_is_my_kvk", {"district": "Nowhere At All", "state": "Nowhere"})
    assert out["found"] is False
    assert out["call_centre"]["number"]
    assert "do not invent" in out["what_to_do"].lower()


def test_both_tools_are_readable_on_a_phone_call_and_change_nothing():
    for name in ("where_is_my_kvk", "district_rice_history"):
        tool = REGISTRY[name]
        assert tool.writes is False, name
        assert "phone" in tool.channels, name
        assert tool.confirm == "", name
