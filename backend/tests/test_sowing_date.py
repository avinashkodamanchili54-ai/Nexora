"""The growth stage must come from a real sowing date, or say it is not known.

A wrong stage changes the spraying advice a farmer gets, so a guess is worse than nothing.
"""
from datetime import date, timedelta

from app.routers.farmers import UNKNOWN_STAGE, _compute_growth_stage
from app.models.schemas import FarmerRegisterRequest


def _d(days_ago):
    return (date.today() - timedelta(days=days_ago)).strftime("%Y-%m-%d")


def test_no_sowing_date_is_not_guessed():
    for missing in ("", "   ", "not sure", "15-10-2026", "2026-13-45", None):
        days, stage = _compute_growth_stage(missing)
        assert days is None, missing
        assert stage == UNKNOWN_STAGE, missing


def test_a_date_in_the_future_tells_us_nothing():
    days, stage = _compute_growth_stage((date.today() + timedelta(days=5)).strftime("%Y-%m-%d"))
    assert (days, stage) == (None, UNKNOWN_STAGE)


def test_a_date_older_than_any_season_is_not_used():
    days, stage = _compute_growth_stage(_d(500))
    assert (days, stage) == (None, UNKNOWN_STAGE)


def test_real_dates_give_the_stage_and_the_day_count():
    for days_ago, expected in ((0, "Seedling / Nursery"), (20, "Seedling / Nursery"),
                               (21, "Vegetative / Tillering"), (55, "Vegetative / Tillering"),
                               (56, "Reproductive / Flowering"), (85, "Reproductive / Flowering"),
                               (86, "Ripening / Maturity"), (400, "Ripening / Maturity")):
        days, stage = _compute_growth_stage(_d(days_ago))
        assert days == days_ago, (days_ago, days)
        assert stage == expected, (days_ago, stage)


def test_no_invented_sowing_date_is_stored():
    """The form used to carry a made-up date, so a farmer who gave none still got one."""
    assert FarmerRegisterRequest(name="Test", phone="9999999999").sowing_date == ""


# ── the stage is the server's to decide, not the browser's ────────────────────

from app.services import growth_stage


def test_the_server_overrides_a_stage_the_browser_sent():
    """A page holding an old value must not be able to store a stage that contradicts the date."""
    sent = {"sowing_date": _d(95), "growth_stage": "Sowing date not given", "days_after_sowing": None}
    fixed = growth_stage.applied_to(sent)
    assert fixed["growth_stage"] == "Ripening / Maturity"
    assert fixed["days_after_sowing"] == 95
    assert fixed["sowing_date"] == sent["sowing_date"]       # the farmer's own value is untouched


def test_the_server_also_overrides_a_stage_invented_without_a_date():
    fixed = growth_stage.applied_to({"sowing_date": "", "growth_stage": "Vegetative / Tillering"})
    assert fixed["growth_stage"] == growth_stage.UNKNOWN_STAGE
    assert fixed["days_after_sowing"] is None


def test_a_profile_with_no_sowing_date_key_is_still_handled():
    assert growth_stage.applied_to({})["growth_stage"] == growth_stage.UNKNOWN_STAGE
    assert growth_stage.applied_to(None)["growth_stage"] == growth_stage.UNKNOWN_STAGE


def test_both_routers_share_one_definition():
    from app.routers import farmers
    assert farmers._compute_growth_stage is growth_stage.compute
