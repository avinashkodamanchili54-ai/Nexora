"""Check steps 4 and 5 against REAL farmer fields, once real fields exist.

Steps 4 (weak spots) and 5 (planting date from radar) are built but not released, because they
have never been checked against a real field outline or a real planting date. This script is the
check. It reads the fields farmers actually saved, throws out the ones that cannot settle
anything, and scores what is left.

It invents nothing. If no field qualifies it says so and scores nothing.

  python3 scripts/geo_real_fields.py gate          # which saved fields can be used, and why not
  python3 scripts/geo_real_fields.py planting      # step 5: guessed planting day vs the farmer's own date
  python3 scripts/geo_real_fields.py spots         # step 4: weak spots on real outlines
"""
import json
import sys
from collections import Counter
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.dont_write_bytecode = True

from app.services import geospatial_service as G          # noqa: E402
from app.services import geospatial_trials as T           # noqa: E402

FARMERS = ROOT / "local_data" / "farmers.json"

# The form used to carry this date for anyone who gave none, so it proves nothing about a field.
PLANTED_BY_THE_FORM = "2026-10-15"
MIN_CORNERS = 4          # three taps mark a triangle, not a field
SEASON = (date(2026, 6, 1), date(2026, 12, 24))


def saved_fields():
    if not FARMERS.exists():
        return []
    return [dict(v, farmer_id=k) for k, v in json.loads(FARMERS.read_text(encoding="utf-8")).items()]


def why_unusable(f):
    """Returns the reason this field cannot test anything, or None if it can."""
    ring = [(p["lon"], p["lat"]) for p in (f.get("boundary_coords") or []) if "lon" in p and "lat" in p]
    if len(ring) < MIN_CORNERS:
        return f"outline has {len(ring)} corners, needs {MIN_CORNERS}"
    sown = (f.get("sowing_date") or "").strip()
    if not sown:
        return "no sowing date"
    if sown == PLANTED_BY_THE_FORM:
        return "sowing date is the one the form filled in, not the farmer's"
    try:
        day = date.fromisoformat(sown)
    except ValueError:
        return f"sowing date {sown!r} is not a date"
    if not SEASON[0] <= day <= SEASON[1]:
        return f"sown {day} is outside the season we have images for"
    lon = sum(p[0] for p in ring) / len(ring)
    lat = sum(p[1] for p in ring) / len(ring)
    if not (G.INDIA[1] <= lon <= G.INDIA[3] and G.INDIA[0] <= lat <= G.INDIA[2]):
        return "outside India"
    return None


def usable():
    out, reasons = [], Counter()
    for f in saved_fields():
        bad = why_unusable(f)
        if bad:
            reasons[bad] += 1
        else:
            out.append(f)
    return out, reasons


def ring_of(f):
    return [(p["lon"], p["lat"]) for p in f["boundary_coords"]]


def gate():
    fields = saved_fields()
    ok, reasons = usable()
    print(f"saved fields: {len(fields)}")
    print(f"usable for a real check: {len(ok)}")
    for reason, n in reasons.most_common():
        print(f"  thrown out, {n:3d}: {reason}")
    if not ok:
        print("\nNothing to score. Steps 4 and 5 stay unproven until real outlines with real")
        print("sowing dates are drawn in the app. No number is produced here.")
    return ok


def planting():
    """Step 5 scored the only way that counts: against the date the farmer gave."""
    ok = gate()
    if not ok:
        return
    print("\nfield                 farmer's date   radar guess   days apart")
    gaps = []
    for f in ok:
        hist = T.radar_history(ring_of(f), *SEASON)
        guess = T.planting_guess(hist)
        sown = f["sowing_date"]
        if guess is None:
            print(f"{f['farmer_id']:20s}  {sown}      no pattern    -")
            continue
        gap = abs((date.fromisoformat(guess) - date.fromisoformat(sown)).days)
        gaps.append(gap)
        print(f"{f['farmer_id']:20s}  {sown}      {guess}    {gap}")
    if gaps:
        gaps.sort()
        print(f"\nguessed on {len(gaps)} of {len(ok)} fields | median {gaps[len(gaps)//2]} days off"
              f" | worst {gaps[-1]} days off")
        print("A guess is only useful if it lands within about a week of the real date.")


def spots():
    """Step 4 on real outlines instead of 90 m squares on mapped cropland."""
    ok = gate()
    if not ok:
        return
    print("\nfield                 result")
    for f in ok:
        r = T.weak_spots(ring_of(f))
        if not r["available"]:
            print(f"{f['farmer_id']:20s}  nothing to show: {r['reason']}")
        else:
            print(f"{f['farmer_id']:20s}  {len(r['spots'])} weak patch(es)")
    print("\nA flagged patch still means nothing until someone walks the field and looks.")


if __name__ == "__main__":
    {"gate": gate, "planting": planting, "spots": spots}[(sys.argv[1:] or ["gate"])[0]]()
