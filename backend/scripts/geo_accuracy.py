"""Score the satellite rules on saved cut-outs (see geo_accuracy_fetch.py).

Fixed before any result was seen, 25 December 2026:
- Reading: against Landsat within 3 days. Bad = more than 0.10 away once the usual gap between the satellites is removed.
- Trend: against the Landsat change between the same two periods. A "rising" or "falling" is right when Landsat moved
  the same way by more than 0.05, and wrong otherwise. Missed = Landsat moved 0.15 or more and the app did not say so.
- Weak patch: right when the square is still 0.10 below the middle of the field on the next clear image, 5 to 40 days
  later. This shows the patch is lasting, NOT that the crop has a problem.
Rules are chosen on the trial outlines only. The other places are used once, for the final check.
"""
import pickle
import sys
from datetime import date, timedelta
from pathlib import Path
from statistics import median

import numpy as np

from app.services import geospatial_service as G
from app.services import geospatial_trials as T

D = date.fromisoformat
CHECK = ("karnal", "raichur", "bardhaman", "westgodavari", "nagpur")
CLOUDY = (3, 8, 9, 10)


def erode(m):
    p = np.pad(m, 1)
    return p[1:-1, 1:-1] & p[:-2, 1:-1] & p[2:, 1:-1] & p[1:-1, :-2] & p[1:-1, 2:]


def grids(field, near=None, haze=None, hot=None):
    """Clear Sentinel-2 images, one a day. near: most cloud allowed in the box around it. haze: most blue light allowed.
    hot: the same, allowing for bright soil (haze adds more blue than red)."""
    tiles = [s["tile"] for s in field["s2"]]
    out = {}
    for s in sorted(field["s2"], key=lambda s: (-tiles.count(s["tile"]), s["tile"])):
        inside = erode(s["inside"])
        red, nir, blue = (s[k].astype(float) for k in ("red", "nir", "blue"))
        clear = inside & np.isin(s["mask"], G.CLEAR_CLASSES) & (red > 0) & (nir > 0)
        if s["day"] in out or inside.sum() < G.MIN_PIXELS or clear.sum() < G.MIN_CLEAR * inside.sum():
            continue
        red, nir, blue = (np.maximum(b + s["offset"], 1) for b in (red, nir, blue))
        if near is not None and np.isin(s["mask"], CLOUDY).mean() > near:
            continue
        if haze is not None and np.median(blue[clear]) / 10000 > haze:
            continue
        if hot is not None and np.median((blue - 0.5 * red)[clear]) / 10000 > hot:
            continue
        out[s["day"]] = {"day": s["day"], "clear": clear, "ndvi": (nir - red) / (nir + red), "place": (s["crs"], s["corner"])}
    return [out[d] for d in sorted(out)]


def reference(field):
    out = {}
    for s in field["landsat"]:
        clean = ((s["mask"] & 0b11111) == 0) & (s["mask"] > 1)
        if clean.mean() < 0.9:  # only very clear images may judge
            continue
        red, nir = (np.maximum(s[k] * 0.0000275 - 0.2, 0.001) for k in ("red", "nir"))
        out[s["day"]] = float(np.median(((nir - red) / (nir + red))[s["inside"] & clean]))
    return out


def level(rows):
    return [{"date": r["day"], "ndvi": float(np.median(r["ndvi"][r["clear"]]))} for r in rows]


def readings_score(fields, **rule):
    pairs, days = [], 0
    for f in fields:
        ref, rows = reference(f), level(grids(f, **rule))
        days += len(rows)
        for r in rows:
            close = [(abs((D(r["date"]) - D(d)).days), v) for d, v in ref.items() if abs((D(r["date"]) - D(d)).days) <= 3]
            if close:
                pairs.append((r["ndvi"], min(close)[1]))
    a, b = np.array(pairs).T
    gap = np.median(a - b)
    return {"images": days, "pairs": len(a), "corr": np.corrcoef(a, b)[0, 1], "gap": gap,
            "typical_error": np.median(abs(a - b - gap)), "bad": (abs(a - b - gap) > 0.10).mean()}


def trend_score(fields, trend=G.summarise_trend, window=(25, 55), **rule):
    said, right, moved, missed, opposite, days, answered = 0, 0, 0, 0, 0, 0, 0
    for f in fields:
        ref, rows = reference(f), level(grids(f, **rule))
        for k in range(90, 358, 7):
            today = date(2026, 1, 1) + timedelta(days=k)
            past = [r for r in rows if D(r["date"]) <= today and (today - D(r["date"])).days <= G.WINDOW_DAYS]
            says = trend(past, today)
            days += 1
            answered += says != "unknown"
            if says == "unknown":
                continue
            last = D(past[-1]["date"])
            now = [v for d, v in ref.items() if abs((D(d) - last).days) <= 8]
            before = [v for d, v in ref.items() if window[0] <= (last - D(d)).days <= window[1]]
            if not now or not before:
                continue
            change = median(now) - median(before)
            sign = {"rising": 1, "falling": -1}.get(says, 0)
            if sign:
                said += 1
                right += sign * change > 0.05
                opposite += sign * change < -0.05
            if abs(change) >= 0.15:
                moved += 1
                missed += sign * change <= 0
    return {"answered": answered / days, "said": said, "precision": right / max(1, said), "opposite": opposite,
            "moved": moved, "caught": 1 - missed / max(1, moved)}


def patch_score(fields, images=2, drop=T.WEAK_DROP, size=T.MIN_SPOT_PIXELS, span=0, **rule):
    """Each field is judged at most once a month, so one lasting patch is not counted every week."""
    fields_seen, patches, kept, squares, squares_right, other, other_low = 0, 0, 0, 0, 0, 0, 0
    old, T.WEAK_DROP = T.WEAK_DROP, drop
    try:
        for f in fields:
            rows, last = grids(f, **rule), None
            for i in range(images - 1, len(rows) - 1):
                newest = D(rows[i]["day"])
                if last and (newest - last).days < 30:
                    continue
                past = [r for r in rows[:i + 1] if r["place"] == rows[i]["place"] and (newest - D(r["day"])).days <= G.RECENT_DAYS][-images:]
                later = [r for r in rows[i + 1:] if r["place"] == rows[i]["place"] and 5 <= (D(r["day"]) - newest).days <= 40][:1]
                if len(past) < images or not later or (newest - D(past[0]["day"])).days < span:
                    continue
                mid = lambda g: float(np.median(g["ndvi"][g["clear"]]))
                if min(mid(g) for g in past + later) < T.MIN_FIELD_NDVI:
                    continue
                last, seen = newest, later[0]
                fields_seen += 1
                low = seen["ndvi"] < mid(seen) - 0.10
                flagged = np.zeros_like(low)
                for group in T._groups(T.weak_mask(past)):
                    if len(group) < size:
                        continue
                    here = np.array([low[p] for p in group if seen["clear"][p]])
                    if len(here):
                        patches += 1
                        kept += here.mean() >= 0.5
                        flagged[tuple(np.array(group).T)] = True
                ok = seen["clear"]
                squares += int((ok & flagged).sum()); squares_right += int((ok & flagged & low).sum())
                other += int((ok & ~flagged).sum()); other_low += int((ok & ~flagged & low).sum())
    finally:
        T.WEAK_DROP = old
    return {"field_months": fields_seen, "patches": patches, "patch_lasted": kept / max(1, patches),
            "squares": squares, "square_precision": squares_right / max(1, squares),
            "weak_squares_found": squares_right / max(1, squares_right + other_low)}


def trend_before(readings, today):
    """The app's rule until 25 December 2026, kept for comparison."""
    if not readings or (today - D(readings[-1]["date"])).days > 30:
        return "unknown"
    last = D(readings[-1]["date"])
    earlier = [r["ndvi"] for r in readings[:-2] if 20 <= (last - D(r["date"])).days <= 60][-2:]
    if len(earlier) < 2:
        return "unknown"
    change = median(r["ndvi"] for r in readings[-2:]) - median(earlier)
    return "steady" if abs(change) < 0.10 else "rising" if change > 0 else "falling"


def show(title, r):
    print(f"  {title:34s}", "  ".join(f"{k} {v:.3f}" if isinstance(v, float) else f"{k} {v}" for k, v in r.items()))


def load(folder, check):
    return [f for f in (pickle.loads(p.read_bytes()) for p in sorted(Path(folder).glob("*.pkl"))) if f["name"].startswith(CHECK) == check]


if __name__ == "__main__":
    folder, check = sys.argv[1], "check" in sys.argv[2:]
    fields = load(folder, check)
    print("final check places" if check else "trial outlines", len(fields))
    for name, rule, trend in (("before", {}, trend_before), ("now", {"hot": G.MAX_HAZE}, G.summarise_trend)):
        show(f"reading, {name}", readings_score(fields, **rule))
        for window in ((25, 55), (20, 60), (30, 45)):
            show(f"trend, {name}, {window}", trend_score(fields, trend, window, **rule))
        show(f"weak patch, {name}", patch_score(fields, **rule))
