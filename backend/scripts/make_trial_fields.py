"""Build irregular field-shaped outlines on land the satellite says is cropland.

These are NOT farms and NOT farmer records. They exist to exercise steps 4 and 5 on realistic
field shapes instead of tidy 90 m squares. They carry no planting date, because nobody knows when
these places were planted: a date here would be invented, and an invented date cannot test step 5.
"""
import json
import math
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.dont_write_bytecode = True

import rasterio                                            # noqa: E402
from rasterio.windows import from_bounds                   # noqa: E402

from app.services import geospatial_service as G           # noqa: E402

g = G.geospatial_service
PLACES = {                      # lon, lat, how many fields
    "tekkali": (84.2300, 18.6000, 5),
    "guntur": (80.6000, 16.2000, 3),
    "nalgonda": (79.5500, 17.0500, 3),
    "thanjavur": (79.2000, 10.8500, 3),
}
CROPLAND = 40                   # ESA WorldCover class for cropland


def polygon(lon, lat, acres, corners, rng):
    """An irregular closed outline of roughly this many acres, as a farmer would trace it."""
    r = math.sqrt(acres * 4046.86 / math.pi)               # metres
    pts = []
    for i in range(corners):
        a = 2 * math.pi * i / corners + rng.uniform(-0.25, 0.25)
        d = r * rng.uniform(0.75, 1.25)
        pts.append((lon + d * math.cos(a) / (111320 * math.cos(math.radians(lat))),
                    lat + d * math.sin(a) / 111320))
    return pts


def main():
    rng = random.Random(11)
    token = g._json("https://planetarycomputer.microsoft.com/api/sas/v1/token/esa-worldcover")["token"]
    out = []
    for place, (lon, lat, want) in PLACES.items():
        feat = g._json(G.PLANETARY, {"collections": ["esa-worldcover"],
                                     "intersects": {"type": "Point", "coordinates": [lon, lat]},
                                     "limit": 200})["features"][0]
        found = 0
        with rasterio.open(feat["assets"]["map"]["href"] + "?" + token) as d:
            for _ in range(600):
                if found >= want:
                    break
                x = lon + rng.uniform(-0.06, 0.06)
                y = lat + rng.uniform(-0.06, 0.06)
                win = from_bounds(x - 0.0006, y - 0.0006, x + 0.0006, y + 0.0006, d.transform)
                if (d.read(1, window=win) == CROPLAND).mean() < 0.95:
                    continue
                acres = round(rng.uniform(1.2, 3.0), 2)
                ring = polygon(x, y, acres, rng.choice([5, 6, 7, 8]), rng)
                health = g.field_health(boundary=ring)
                if not health["available"]:
                    continue                                 # no clear view: useless for a trial
                out.append({"id": f"{place}-{found + 1}", "place": place, "asked_acres": acres,
                            "measured_acres": health["acres"], "corners": len(ring),
                            "readings": health["readings"],
                            "boundary_coords": [{"lon": round(a, 6), "lat": round(b, 6)} for a, b in ring]})
                found += 1
                print(f"{place}-{found}: {len(ring)} corners, {health['acres']} acres, "
                      f"{len(health['readings'])} clear views", flush=True)
    path = ROOT / "scripts" / "trial_fields.json"
    path.write_text(json.dumps({
        "WHAT_THIS_IS": "Test outlines on satellite-confirmed cropland. NOT farms, NOT farmer records.",
        "NO_PLANTING_DATES": "Nobody knows when these were planted, so step 5 cannot be scored here.",
        "fields": out,
    }, indent=1), encoding="utf-8")
    print(f"\nwrote {len(out)} outlines to {path}")


if __name__ == "__main__":
    main()
