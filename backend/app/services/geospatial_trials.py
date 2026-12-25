"""NOT PROVEN. Not connected to any farmer screen, chat answer or web address.

Weak spots (step 4) and radar (step 5) of docs/GEOSPATIAL_PLAN.md. They may be released only after
`scripts/geo_field_trial.py score` passes on real fields. The limits below are our own starting
choices, not values from a study.
"""

from datetime import date, timedelta
import math
from statistics import median
from typing import List, Optional

import numpy as np

from app.services.geospatial_service import (
    PLANETARY, RECENT_DAYS, GeospatialService, Ring, _inside, geospatial_service,
)

RADAR_TOKEN = "https://planetarycomputer.microsoft.com/api/sas/v1/token/sentinel-1-rtc"
WEAK_DROP = 0.10  # NDVI below the middle of the field
MIN_SPOT_PIXELS = 3  # 10 m squares that touch each other
MIN_FIELD_NDVI = 0.40  # below this there may be no growing crop, so "weak" means nothing
MIN_RADAR_PIXELS = 20  # radar is speckled, so a small field is refused
RISE_DB, RISE_DAYS = 3.0, 60  # radar rise that must follow planting


def _groups(mask: np.ndarray) -> List[list]:
    """Groups of touching squares."""
    left = {tuple(int(v) for v in p) for p in np.argwhere(mask)}
    groups = []
    while left:
        todo, group = [left.pop()], []
        while todo:
            r, c = todo.pop()
            group.append((r, c))
            for near in ((r + 1, c), (r - 1, c), (r, c + 1), (r, c - 1)):
                if near in left:
                    left.remove(near)
                    todo.append(near)
        groups.append(sorted(group))
    return groups


def _place(grid: dict, row: float, col: float) -> tuple:
    from rasterio.warp import transform

    box = grid["box"]
    lon, lat = transform(grid["crs"], "EPSG:4326", [box.c + (col + 0.5) * box.a], [box.f + (row + 0.5) * box.e])
    return round(lat[0], 6), round(lon[0], 6)


def weak_mask(grids: List[dict]) -> np.ndarray:
    """Squares that are clearly below the middle of the field in every image given."""
    weak = np.ones(grids[0]["clear"].shape, bool)
    for g in grids:
        weak &= g["clear"] & (g["ndvi"] < np.median(g["ndvi"][g["clear"]]) - WEAK_DROP)
    return weak


def clear_grids(ring: Ring, count: int, service: GeospatialService = geospatial_service,
                end: Optional[date] = None, days: int = RECENT_DAYS) -> List[dict]:
    """The newest clear images of the field, newest first, all on the same grid."""
    end = end or date.today()
    lon, lat = (sum(p[i] for p in ring) / len(ring) for i in (0, 1))
    grids: List[dict] = []
    for scene in sorted(service._earth_search(lon, lat, end - timedelta(days=days), end), reverse=True,
                        key=lambda s: (s.day, s.tile)):
        if any(g["day"] == scene.day for g in grids):
            continue
        grid = service._read_grid(scene, ring, True)
        if grid and (not grids or (grid["box"] == grids[0]["box"] and grid["crs"] == grids[0]["crs"])):
            grids.append(grid)
        if len(grids) == count:
            break
    return grids


def weak_spots(ring: Ring, service: GeospatialService = geospatial_service, end: Optional[date] = None) -> dict:
    grids = clear_grids(ring, 2, service, end)
    if len(grids) < 2:
        return {"available": False, "reason": "needs_two_clear_images", "spots": []}
    if min(float(np.median(g["ndvi"][g["clear"]])) for g in grids) < MIN_FIELD_NDVI:
        return {"available": False, "reason": "no_green_crop", "spots": []}
    spots = []
    for group in _groups(weak_mask(grids)):
        if len(group) < MIN_SPOT_PIXELS:
            continue
        mr, mc = np.mean(group, axis=0)
        r, c = min(group, key=lambda p: (p[0] - mr) ** 2 + (p[1] - mc) ** 2)  # always a point inside the spot
        lat, lon = _place(grids[0], r, c)
        spots.append({"lat": lat, "lon": lon, "area_m2": 100 * len(group)})
    return {"available": True, "reason": None, "spots": spots, "images": [g["day"] for g in grids]}


def nearby_position(ring: Ring, service: GeospatialService = geospatial_service, end: Optional[date] = None,
                    reach_m: int = 500) -> dict:
    """Share of the clear land within reach that is less green than this field. The crops nearby are unknown."""
    grids = clear_grids(ring, 1, service, end)
    if not grids:
        return {"available": False, "reason": "no_clear_view"}
    lon, lat = (sum(p[i] for p in ring) / len(ring) for i in (0, 1))
    dy = reach_m / 111320
    dx = dy / math.cos(math.radians(lat))
    around = [(lon - dx, lat - dy), (lon + dx, lat - dy), (lon + dx, lat + dy), (lon - dx, lat + dy)]
    day = date.fromisoformat(grids[0]["day"])
    wide = next((g for g in clear_grids(around, 1, service, day, 0)), None)
    if wide is None:
        return {"available": False, "reason": "no_clear_view"}
    from rasterio.warp import transform

    xs, ys = transform("EPSG:4326", wide["crs"], [p[0] for p in ring], [p[1] for p in ring])
    others = wide["clear"] & ~_inside(list(zip(xs, ys)), wide["box"], wide["clear"].shape)
    own = float(np.median(grids[0]["ndvi"][grids[0]["clear"]]))
    return {"available": True, "reason": None, "date": grids[0]["day"], "ndvi": round(own, 3),
            "nearby_ndvi": round(float(np.median(wide["ndvi"][others])), 3),
            "percent_less_green": round(100 * float((wide["ndvi"][others] < own).mean()))}


# ---- radar -------------------------------------------------------------------
def radar_scenes(lon: float, lat: float, start: date, end: date, service: GeospatialService = geospatial_service) -> list:
    """(day, orbit, {vh, vv}). Only the most frequent orbit, because the viewing angle changes the values."""
    query = {**service._query(lon, lat, start, end), "collections": ["sentinel-1-rtc"]}
    features = service._json(PLANETARY, query)["features"]
    token = service._json(RADAR_TOKEN)["token"]
    rows = [(f["properties"]["datetime"][:10], f["properties"]["sat:relative_orbit"],
             {k: f"{f['assets'][k]['href']}?{token}" for k in ("vh", "vv")})
            for f in features if {"vh", "vv"} <= set(f["assets"])]
    orbits = [r[1] for r in rows]
    best = max(sorted(set(orbits)), key=orbits.count, default=None)
    return sorted((r for r in rows if r[1] == best), key=lambda r: r[0])


def read_radar(bands: dict, ring: Ring) -> Optional[dict]:
    """Average radar strength of the field in decibels, or None when the image does not cover it."""
    import rasterio
    from rasterio.warp import transform
    from rasterio.windows import Window
    from rasterio.windows import transform as window_transform

    out = {}
    with rasterio.Env(GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR", CPL_VSIL_CURL_ALLOWED_EXTENSIONS=".tif,.tiff",
                      GDAL_HTTP_TIMEOUT="20", GDAL_HTTP_MAX_RETRY="2", GDAL_CACHEMAX=32):
        for name in ("vh", "vv"):
            with rasterio.open(bands[name]) as src:
                xs, ys = transform("EPSG:4326", src.crs, [p[0] for p in ring], [p[1] for p in ring])
                t = src.transform
                c0, c1 = math.floor((min(xs) - t.c) / t.a), math.ceil((max(xs) - t.c) / t.a)
                r0, r1 = math.floor((max(ys) - t.f) / t.e), math.ceil((min(ys) - t.f) / t.e)
                if c0 < 0 or r0 < 0 or c1 > src.width or r1 > src.height:
                    return None
                window = Window(c0, r0, c1 - c0, r1 - r0)
                raw = src.read(1, window=window).astype(float)
                inside = _inside(list(zip(xs, ys)), window_transform(window, t), raw.shape)
                good = inside & np.isfinite(raw) & (raw > 0)
                if inside.sum() < MIN_RADAR_PIXELS or good.sum() < 0.95 * inside.sum():
                    return None
                out[name] = round(10 * math.log10(float(raw[good].mean())), 2)
    return out


def radar_history(ring: Ring, start: date, end: date, service: GeospatialService = geospatial_service) -> List[dict]:
    from concurrent.futures import ThreadPoolExecutor

    lon, lat = (sum(p[i] for p in ring) / len(ring) for i in (0, 1))
    scenes = radar_scenes(lon, lat, start, end, service)

    def read(scene):
        try:
            return read_radar(scene[2], ring), 0
        except Exception:
            return None, 1

    with ThreadPoolExecutor(6) as pool:
        results = list(pool.map(read, scenes))
    if sum(failed for _, failed in results) > len(scenes) / 4:
        raise OSError("Too many radar images could not be read")  # never judge a season on a broken history
    values = [v for v, _ in results]
    by_day = {s[0]: {"date": s[0], "orbit": s[1], **v} for s, v in zip(scenes, values) if v}
    return [by_day[d] for d in sorted(by_day)]


def planting_guess(history: List[dict]) -> Optional[str]:
    """Day of the lowest radar value that is followed by a strong rise, as in a flooded, newly planted paddy.

    A guess to be tested. Returns None instead of a date when the pattern is missing.
    """
    best = None
    for i, row in enumerate(history):
        day = date.fromisoformat(row["date"])
        later = [r["vh"] for r in history[i + 1:] if (date.fromisoformat(r["date"]) - day).days <= RISE_DAYS]
        if len(later) >= 2 and median(sorted(later)[-2:]) - row["vh"] >= RISE_DB and (best is None or row["vh"] < best["vh"]):
            best = row
    return best["date"] if best else None
