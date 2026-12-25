"""Run steps 3, 4 and 5 on the trial outlines and time them.

Step 5 is RUN here, not scored: these places have no known planting date. A number for
"how often the guess is right" cannot come from this file, and none is printed.
"""
import json
import sys
import time
from datetime import date
from pathlib import Path
from statistics import median

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.dont_write_bytecode = True

from app.services import geospatial_service as G          # noqa: E402
from app.services import geospatial_trials as T           # noqa: E402

g = G.geospatial_service
FIELDS = json.loads((ROOT / "scripts" / "trial_fields.json").read_text(encoding="utf-8"))["fields"]
SEASON = (date(2026, 6, 1), date(2026, 12, 24))


def ring(f):
    return [(p["lon"], p["lat"]) for p in f["boundary_coords"]]


def step3():
    print("STEP 3  what the farmer is shown (this is the released feature)")
    print(f"{'field':14s} {'acres':>6s} {'corners':>7s} {'views':>5s} {'latest':>11s} {'ndvi':>6s}  trend        seconds")
    secs, ok = [], 0
    for f in FIELDS:
        t0 = time.time()
        r = g.field_health(boundary=ring(f))
        dt = time.time() - t0
        secs.append(dt)
        if r["available"]:
            ok += 1
            print(f"{f['id']:14s} {r['acres']:6.2f} {f['corners']:7d} {len(r['readings']):5d} "
                  f"{r['latest']['date']:>11s} {r['latest']['ndvi']:6.3f}  {r['trend']:12s} {dt:6.1f}")
        else:
            print(f"{f['id']:14s} {'-':>6s} {f['corners']:7d} {'-':>5s} {'-':>11s} {'-':>6s}  "
                  f"{r['reason']:12s} {dt:6.1f}")
    secs.sort()
    print(f"\nanswered {ok} of {len(FIELDS)} | time per field: median {median(secs):.1f}s, "
          f"worst {secs[-1]:.1f}s")
    return secs


def step4(end=None):
    when = f" as at {end}" if end else " as at today"
    print(f"\nSTEP 4  weak patches{when} (BUILT, NOT RELEASED)")
    found = shown = 0
    for f in FIELDS:
        r = T.weak_spots(ring(f), end=end)
        if not r["available"]:
            print(f"{f['id']:14s} nothing to show: {r['reason']}")
            continue
        shown += 1
        found += len(r["spots"])
        print(f"{f['id']:14s} {len(r['spots'])} patch(es)")
    print(f"\nran on {shown} of {len(FIELDS)} outlines, {found} patches flagged in total")
    print("Whether any patch is a real problem is NOT settled here: that needs a field visit.")


def step5():
    print("\nSTEP 5  planting day from radar (BUILT, NOT RELEASED)")
    print(f"{'field':14s} {'radar views':>11s}  {'guessed planting':>16s}   truth")
    guessed = 0
    for f in FIELDS:
        try:
            hist = T.radar_history(ring(f), *SEASON)
        except OSError as e:
            print(f"{f['id']:14s} {'-':>11s}  {'radar unusable':>16s}   - ({e})")
            continue
        q = T.planting_guess(hist)
        guessed += q is not None
        print(f"{f['id']:14s} {len(hist):11d}  {(q or 'no pattern'):>16s}   not known")
    print(f"\nproduced a guess on {guessed} of {len(FIELDS)} outlines.")
    print("NOT A SCORE. No planting date is known for any of these places, so nothing here says")
    print("whether a guess is right. Step 5 stays unproven until real farmer dates exist.")


if __name__ == "__main__":
    which = (sys.argv[1:] or ["all"])[0]
    if which in ("all", "3"):
        step3()
    if which in ("all", "4"):
        step4()
        step4(date(2026, 10, 31))   # in the growing season, when the feature would actually run
    if which in ("all", "5"):
        step5()
