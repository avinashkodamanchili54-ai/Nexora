"""Save one year of small image cut-outs, so satellite rules can be compared without downloading again.

For each test outline: Sentinel-2 (what the app uses) and Landsat 8/9 (a separate satellite, used only as the
reference). Test outlines are cropland squares or the outlines in trial_fields.json, not farmers' fields.

  python -m scripts.geo_accuracy_fetch OUT_DIR trial            # the 14 trial outlines, for choosing rules
  python -m scripts.geo_accuracy_fetch OUT_DIR karnal raichur   # other places, for the final check only
"""
import json
import math
import pickle
import random
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import date
from pathlib import Path

import numpy as np
import rasterio
from rasterio.enums import Resampling
from rasterio.warp import transform
from rasterio.windows import Window, from_bounds
from rasterio.windows import transform as window_transform

from app.services import geospatial_service as G

g = G.geospatial_service
START, END = date(2026, 1, 1), date(2026, 12, 24)
CHECK_PLACES = {"karnal": (77.00, 29.70), "raichur": (77.30, 16.20), "bardhaman": (87.90, 23.20),
                "westgodavari": (81.50, 16.80), "nagpur": (79.10, 21.30)}
MARGIN_M = 100  # clouds just outside the field matter too
ENV = dict(GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR", GDAL_HTTP_TIMEOUT="20", GDAL_HTTP_MAX_RETRY="2", GDAL_CACHEMAX=32, GDAL_INGESTED_BYTES_AT_OPEN="65536")


def squares(name, count=4, half=65):
    """Squares of about 4 acres on land that is at least 95% cropland."""
    lon, lat = CHECK_PLACES[name]
    rng = random.Random(name)
    token = g._json("https://planetarycomputer.microsoft.com/api/sas/v1/token/esa-worldcover")["token"]
    land = g._json(G.PLANETARY, {"collections": ["esa-worldcover"], "limit": 5,
                                 "intersects": {"type": "Point", "coordinates": [lon, lat]}})["features"][0]
    out = []
    with rasterio.open(land["assets"]["map"]["href"] + "?" + token) as src:
        for _ in range(300):
            x, y = lon + rng.uniform(-.06, .06), lat + rng.uniform(-.06, .06)
            dy = half / 111320
            dx = dy / math.cos(math.radians(y))
            if (src.read(1, window=from_bounds(x - dx, y - dy, x + dx, y + dy, src.transform)) == 40).mean() >= .95:
                out.append((f"{name}-{len(out) + 1}", [(x - dx, y - dy), (x + dx, y - dy), (x + dx, y + dy), (x - dx, y + dy)]))
            if len(out) == count:
                break
    return out


def cut_all(bands, rings, cell, first):
    """For every outline, the same box from each band. Images are opened once and shared by all outlines."""
    got = [{} for _ in rings]
    with rasterio.Env(**ENV):
        for name, url in bands.items():
            if not any(g is not None for g in got):
                break
            with rasterio.open(url) as src:
                t = src.transform
                for i, ring in enumerate(rings):
                    c = got[i]
                    if c is None:
                        continue
                    if not c:
                        xs, ys = transform("EPSG:4326", src.crs, [p[0] for p in ring], [p[1] for p in ring])
                        c0, r0 = math.floor((min(xs) - MARGIN_M - t.c) / t.a), math.floor((max(ys) + MARGIN_M - t.f) / t.e)
                        c1, r1 = math.ceil((max(xs) + MARGIN_M - t.c) / t.a), math.ceil((min(ys) - MARGIN_M - t.f) / t.e)
                        if c0 < 0 or r0 < 0 or c1 > src.width or r1 > src.height:
                            got[i] = None
                            continue
                        k = round(t.a / cell)
                        shape = ((r1 - r0) * k, (c1 - c0) * k)
                        box = window_transform(Window(c0, r0, c1 - c0, r1 - r0), t) @ rasterio.Affine.scale(1 / k)
                        c.update(inside=G._inside(list(zip(xs, ys)), box, shape), crs=str(src.crs), corner=(box.c, box.f))
                    shape, (left, top) = c["inside"].shape, c["corner"]
                    window = Window((left - t.c) / t.a, (top - t.f) / t.e, shape[1] * cell / t.a, shape[0] * cell / -t.e)
                    c[name] = src.read(1, window=window, out_shape=shape, resampling=Resampling.nearest)
                    if name == "mask" and not first(c[name][c["inside"]]):
                        got[i] = None
    return got


def search(collection, ring):
    lon, lat = (sum(p[i] for p in ring) / len(ring) for i in (0, 1))
    return {**g._query(lon, lat, START, END), "collections": [collection]}


def sentinel(ring):
    rows = []
    for f in g._json(G.EARTH_SEARCH, search("sentinel-2-l2a", ring))["features"]:
        a, p = f["assets"], f["properties"]
        rows.append((p["datetime"][:10], p.get("grid:code", ""), p.get("eo:cloud_cover"),
                     0 if p.get("earthsearch:boa_offset_applied") else -1000,
                     {"mask": a["scl"]["href"], "red": a["red"]["href"], "nir": a["nir"]["href"],
                      "blue": a["blue"]["href"]}))
    return rows, 10, lambda v: np.isin(v, G.CLEAR_CLASSES).mean() >= 0.5


def landsat(ring):
    token = g._json("https://planetarycomputer.microsoft.com/api/sas/v1/token/landsat-c2-l2")["token"]
    rows = [(f["properties"]["datetime"][:10], f["id"], f["properties"].get("eo:cloud_cover"), 0,
             {k: f["assets"][v]["href"] + "?" + token for k, v in (("mask", "qa_pixel"), ("red", "red"), ("nir", "nir08"))})
            for f in g._json(G.PLANETARY, search("landsat-c2-l2", ring))["features"]
            if f["properties"].get("platform") in ("landsat-8", "landsat-9") and "red" in f["assets"]]
    return rows, 30, lambda v: ((v & 0b11111) == 0).mean() >= 0.5


def fetch(fields, out):
    """All outlines of one place."""
    fields = [f for f in fields if not (out / f"{f[0]}.pkl").exists()]
    if not fields:
        return
    t0, rings = time.time(), [ring for _, ring in fields]
    saved = [{"name": name, "ring": ring} for name, ring in fields]
    for kind, source in (("s2", sentinel), ("landsat", landsat)):
        rows, cell, first = source(rings[0])

        def one(row):
            for _ in range(2):
                try:
                    return cut_all(row[4], rings, cell, first)
                except Exception:
                    pass
            return None

        with ThreadPoolExecutor(12) as pool:
            results = list(pool.map(one, rows))
        for i, s in enumerate(saved):
            s[kind] = [{"day": r[0], "tile": r[1], "cloud": r[2], "offset": r[3], **c[i]} for r, c in zip(rows, results) if c and c[i]]
            s[kind + "_hidden"] = [(r[0], r[2]) for r, c in zip(rows, results) if c and not c[i]]
            s[kind + "_failed"] = sum(c is None for c in results)
    for s in saved:
        (out / f"{s['name']}.pkl").write_bytes(pickle.dumps(s))
        print(s["name"], "| S2", len(s["s2"]), "hidden", len(s["s2_hidden"]), "failed", s["s2_failed"],
              "| Landsat", len(s["landsat"]), "failed", s["landsat_failed"], "|", round(time.time() - t0), "s", flush=True)


if __name__ == "__main__":
    out = Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=True)
    for place in sys.argv[2:]:
        trial = [f for f in json.loads((Path(__file__).parent / "trial_fields.json").read_text())["fields"]
                 if place == "trial" or f["id"] == place or f["place"] == place]
        fields = [(f["id"], [(p["lon"], p["lat"]) for p in f["boundary_coords"]]) for f in trial] or squares(place)
        fetch(fields, out)
