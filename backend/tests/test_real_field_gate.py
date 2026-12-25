"""The gate that decides which saved fields can test steps 4 and 5.

If the gate wrongly rejected everything, "0 usable fields" would be a bug rather than a finding,
so these check that it accepts a good field and names the right reason for each bad one.
"""
import importlib.util
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("geo_real_fields", ROOT / "scripts" / "geo_real_fields.py")
geo_real_fields = importlib.util.module_from_spec(spec)
sys.modules["geo_real_fields"] = geo_real_fields
spec.loader.exec_module(geo_real_fields)

why = geo_real_fields.why_unusable

# A square near Tekkali, Andhra Pradesh, with a date the farmer typed.
GOOD = {
    "sowing_date": "2026-07-20",
    "boundary_coords": [
        {"lon": 84.2300, "lat": 18.6000}, {"lon": 84.2310, "lat": 18.6000},
        {"lon": 84.2310, "lat": 18.6010}, {"lon": 84.2300, "lat": 18.6010},
    ],
}


def test_a_real_field_is_accepted():
    assert why(GOOD) is None


def test_three_taps_are_not_an_outline():
    f = dict(GOOD, boundary_coords=GOOD["boundary_coords"][:3])
    assert "3 corners" in why(f)


def test_no_outline_at_all():
    assert "0 corners" in why(dict(GOOD, boundary_coords=[]))


def test_a_missing_sowing_date_is_named():
    for blank in ("", "   ", None):
        assert why(dict(GOOD, sowing_date=blank)) == "no sowing date"


def test_the_forms_own_date_is_not_treated_as_the_farmers():
    f = dict(GOOD, sowing_date=geo_real_fields.PLANTED_BY_THE_FORM)
    assert why(f) == "sowing date is the one the form filled in, not the farmer's"


def test_a_date_that_is_not_a_date():
    assert "not a date" in why(dict(GOOD, sowing_date="last monsoon"))


def test_a_date_outside_the_images_we_have():
    assert "outside the season" in why(dict(GOOD, sowing_date="2024-07-20"))


def test_a_field_outside_india():
    far = [{"lon": 2.35, "lat": 48.85}] * 4
    assert why(dict(GOOD, boundary_coords=far)) == "outside India"


def test_every_saved_field_is_either_usable_or_has_a_reason():
    """No saved field may be silently dropped: it is usable, or the gate says why not."""
    ok, reasons = geo_real_fields.usable()
    assert len(ok) + sum(reasons.values()) == len(geo_real_fields.saved_fields())
    for f in ok:
        assert geo_real_fields.why_unusable(f) is None
