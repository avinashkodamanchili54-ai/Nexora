"""Field greenness and moisture from free Sentinel-2 satellite images, for any place in India.

Rules for this file:
- Never invent a reading. A cloudy, missing or failed image is left out and counted.
- Every result carries its image dates, clear share, pixel count and source.
- Greenness is not a diagnosis. This file never names a disease.
"""

from concurrent.futures import ThreadPoolExecutor
from datetime import date, timedelta
import json
import math
from statistics import median
import threading
from typing import List, NamedTuple, Optional, Tuple
import urllib.request

import numpy as np

ACRE_M2 = 4046.8564224
WINDOW_DAYS = 180
MIN_ACRES, MAX_ACRES = 0.5, 250.0
MIN_PIXELS = 8  # 10 m squares left after removing the field edge
MIN_CLEAR = 0.8  # share of the field that must be free of cloud and shadow
CLEAR_CLASSES = (4, 5, 6)  # plants, bare soil, water (flooded paddy)
RECENT_DAYS = 30
TREND_CHANGE = 0.10  # smaller NDVI changes are reported as steady
TREND_NOW_DAYS = 12  # images this close to the latest one describe the field now
TREND_GAP_DAYS = (25, 60)  # compare with images this much older than the latest one
MAX_HAZE = 0.06  # blue light minus half the red. Thin haze that the cloud mask misses adds blue; bright soil adds red
AREA_HALF_M = 100  # half-width of the area view when there is no outline
INDIA = (6.0, 68.0, 37.5, 97.5)  # south, west, north, east

EARTH_SEARCH = "https://earth-search.aws.element84.com/v1/search"
PLANETARY = "https://planetarycomputer.microsoft.com/api/stac/v1/search"
PLANETARY_TOKEN = "https://planetarycomputer.microsoft.com/api/sas/v1/token/sentinel-2-l2a"

MESSAGES = {
    "outside_india": "Please choose a place in India.",
    "bad_outline": "This field outline is not valid. Please draw it again with at least 3 corners.",
    "too_small": "This field is too small or too narrow for the satellite. It needs at least half an acre.",
    "too_large": "This area is too large. Please draw one field of up to 250 acres.",
    "no_clear_view": "Clouds have hidden this place in the recent images. Please check again in a few days.",
    "satellite_unavailable": "Satellite images are not available right now. Please try again later.",
}

Ring = List[Tuple[float, float]]  # (lon, lat) corners


class GeoError(Exception):
    def __init__(self, reason: str) -> None:
        super().__init__(MESSAGES[reason])
        self.reason = reason


class Scene(NamedTuple):
    day: str
    tile: str
    bands: dict  # red, nir, blue, swir, scl -> address
    offset: int  # correction added to the raw band value


def area_acres(ring: Ring) -> float:
    k = math.radians(1) * 6378137
    lat0 = math.radians(sum(p[1] for p in ring) / len(ring))
    xy = [((lon - ring[0][0]) * k * math.cos(lat0), (lat - ring[0][1]) * k) for lon, lat in ring]
    twice = sum(a[0] * b[1] - b[0] * a[1] for a, b in zip(xy, xy[1:] + xy[:1]))
    return abs(twice) / 2 / ACRE_M2


def _crosses(ring: Ring) -> bool:
    """True when two sides of the outline cross each other."""

    def side(a, b, c):
        return (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])

    n = len(ring)
    edges = [(ring[i], ring[(i + 1) % n]) for i in range(n)]
    for i in range(n):
        for j in range(i + 2, n):
            if i == 0 and j == n - 1:
                continue
            (a, b), (c, d) = edges[i], edges[j]
            if side(a, b, c) * side(a, b, d) < 0 and side(c, d, a) * side(c, d, b) < 0:
                return True
    return False


def _inside(corners: list, box, shape: Tuple[int, int]) -> np.ndarray:
    """Which grid squares have their centre inside the outline."""
    x = box.c + (np.arange(shape[1]) + 0.5) * box.a
    y = (box.f + (np.arange(shape[0]) + 0.5) * box.e)[:, None]
    inside = np.zeros(shape, bool)
    for (x1, y1), (x2, y2) in zip(corners, corners[1:] + corners[:1]):
        if y1 != y2:
            inside ^= ((y1 > y) != (y2 > y)) & (x < (x2 - x1) * (y - y1) / (y2 - y1) + x1)
    return inside


def summarise_trend(readings: List[dict], today: Optional[date] = None) -> str:
    """rising, falling, steady or unknown. Needs the latest image and at least two earlier ones.

    The limits were chosen on 14 outlines and checked on 20 others: scripts/geo_accuracy.py.
    """
    today = today or date.today()
    if not readings:
        return "unknown"
    last = date.fromisoformat(readings[-1]["date"])
    near, far = TREND_GAP_DAYS
    age = [(last - date.fromisoformat(r["date"])).days for r in readings]
    now = [r["ndvi"] for r, days in zip(readings, age) if days <= TREND_NOW_DAYS][-3:]
    earlier = [r["ndvi"] for r, days in zip(readings, age) if near <= days <= far][-3:]
    if len(earlier) < 2 or (today - last).days > RECENT_DAYS:
        return "unknown"
    change = median(now) - median(earlier)
    if abs(change) < TREND_CHANGE:
        return "steady"
    return "rising" if change > 0 else "falling"


class GeospatialService:
    def __init__(self) -> None:
        self._cache: dict = {}
        self._lock = threading.Lock()

    # ---- network -------------------------------------------------------------
    def _json(self, url: str, body: Optional[dict] = None) -> dict:
        req = urllib.request.Request(
            url,
            json.dumps(body).encode() if body else None,
            {"Content-Type": "application/json", "User-Agent": "KrishiSakhiAI/1.0"},
        )
        with urllib.request.urlopen(req, timeout=20) as resp:
            return json.loads(resp.read())

    def _query(self, lon: float, lat: float, start: date, end: date) -> dict:
        # The catalogue only gets a point rounded to about 1 km, never a name or phone number.
        return {
            "collections": ["sentinel-2-l2a"],
            "intersects": {"type": "Point", "coordinates": [round(lon, 2), round(lat, 2)]},
            "datetime": f"{start}T00:00:00Z/{end}T23:59:59Z",
            "limit": 250,
        }

    def _earth_search(self, *where) -> List[Scene]:
        scenes = []
        for f in self._json(EARTH_SEARCH, self._query(*where))["features"]:
            a, p = f["assets"], f["properties"]
            scenes.append(
                Scene(
                    p["datetime"][:10],
                    p.get("grid:code", ""),
                    {"red": a["red"]["href"], "nir": a["nir"]["href"], "blue": a["blue"]["href"], "swir": a["swir16"]["href"], "scl": a["scl"]["href"]},
                    0 if p.get("earthsearch:boa_offset_applied") else -1000,
                )
            )
        return scenes

    def newest_image(self, lon: float, lat: float) -> Optional[date]:
        """Date of the newest image in the catalogue, cloudy or not. None when it cannot be asked."""
        today = date.today()
        try:
            days = [s.day for s in self._earth_search(lon, lat, today - timedelta(days=RECENT_DAYS), today)]
        except Exception:
            return None
        return date.fromisoformat(max(days)[:10]) if days else None

    def _planetary(self, *where) -> List[Scene]:
        """Backup source. Its values are not offset-corrected, so 1000 is subtracted."""
        features = self._json(PLANETARY, self._query(*where))["features"]
        token = self._json(PLANETARY_TOKEN)["token"]
        names = {"red": "B04", "nir": "B08", "blue": "B02", "swir": "B11", "scl": "SCL"}
        return [
            Scene(
                f["properties"]["datetime"][:10],
                f["properties"].get("s2:mgrs_tile", ""),
                {k: f"{f['assets'][v]['href']}?{token}" for k, v in names.items()},
                -1000,
            )
            for f in features
        ]

    def _read_grid(self, scene: Scene, ring: Ring, erode: bool) -> Optional[dict]:
        """Greenness and moisture of every 10 m square, or None when cloud hides the place. Raises on a failed read."""
        import rasterio
        from rasterio.enums import Resampling
        from rasterio.warp import transform
        from rasterio.windows import Window
        from rasterio.windows import transform as window_transform

        with rasterio.Env(
            GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR",
            CPL_VSIL_CURL_ALLOWED_EXTENSIONS=".tif",
            GDAL_HTTP_TIMEOUT="20",
            GDAL_HTTP_MAX_RETRY="2",
            GDAL_CACHEMAX=32,
            GDAL_INGESTED_BYTES_AT_OPEN="65536",  # the whole header in one request
        ):
            with rasterio.open(scene.bands["scl"]) as src:  # 20 m grid
                xs, ys = transform("EPSG:4326", src.crs, [p[0] for p in ring], [p[1] for p in ring])
                t = src.transform
                c0, c1 = math.floor((min(xs) - t.c) / t.a), math.ceil((max(xs) - t.c) / t.a)
                r0, r1 = math.floor((max(ys) - t.f) / t.e), math.ceil((min(ys) - t.f) / t.e)
                if c0 < 0 or r0 < 0 or c1 > src.width or r1 > src.height:
                    return None  # this tile does not cover the whole field
                crs = src.crs
                shape = (2 * (r1 - r0), 2 * (c1 - c0))  # the same box on the 10 m grid
                coarse = Window(c0, r0, c1 - c0, r1 - r0)
                scl = src.read(1, window=coarse, out_shape=shape, resampling=Resampling.nearest)
                box = window_transform(coarse, t) @ rasterio.Affine.scale(0.5)

            inside = _inside(list(zip(xs, ys)), box, shape)
            if erode:  # drop edge squares, which mix the field with its surroundings
                p = np.pad(inside, 1)
                inside = p[1:-1, 1:-1] & p[:-2, 1:-1] & p[2:, 1:-1] & p[1:-1, :-2] & p[1:-1, 2:]
            total = int(inside.sum())
            if total < MIN_PIXELS:
                raise GeoError("too_small")
            clear = inside & np.isin(scl, CLEAR_CLASSES)
            if clear.sum() < MIN_CLEAR * total:
                return None

            fine = Window(2 * c0, 2 * r0, shape[1], shape[0])
            band = {}
            for name, window in (("blue", fine), ("red", fine), ("nir", fine), ("swir", coarse)):
                with rasterio.open(scene.bands[name]) as src:
                    raw = src.read(1, window=window, out_shape=shape, resampling=Resampling.nearest).astype(float)
                clear &= raw > 0  # 0 means no data
                band[name] = np.maximum(raw + scene.offset, 1)
                if name == "red" and clear.any() and np.median((band["blue"] - 0.5 * band["red"])[clear]) > 10000 * MAX_HAZE:
                    return None
        if clear.sum() < MIN_CLEAR * total:
            return None
        red, nir, swir = band["red"], band["nir"], band["swir"]
        return {"day": scene.day, "crs": crs, "box": box, "clear": clear, "total": total,
                "ndvi": (nir - red) / (nir + red), "ndmi": (nir - swir) / (nir + swir)}

    def _read_scene(self, scene: Scene, ring: Ring, erode: bool) -> Optional[dict]:
        """One reading, or None when cloud hides the place. Raises on a failed read."""
        grid = self._read_grid(scene, ring, erode)
        if grid is None:
            return None
        clear = grid["clear"]
        return {
            "date": grid["day"],
            "ndvi": round(float(np.median(grid["ndvi"][clear])), 3),
            "ndmi": round(float(np.median(grid["ndmi"][clear])), 3),
            "clear_percent": round(100 * float(clear.sum()) / grid["total"]),
            "pixels": int(clear.sum()),
        }

    # ---- calculation -----------------------------------------------------------
    def _readings(self, scenes: List[Scene], ring: Ring, erode: bool) -> Tuple[List[dict], int, int]:
        """Clear readings, number of image days checked, number of failed reads."""
        by_day: dict = {}
        counts: dict = {}
        for s in scenes:
            counts[s.tile] = counts.get(s.tile, 0) + 1
        # Neighbouring tiles repeat the same day. Prefer one tile so the series stays consistent.
        for s in sorted(scenes, key=lambda s: (-counts[s.tile], s.tile)):
            by_day.setdefault(s.day, []).append(s)

        def one_day(options: List[Scene]):
            failed = False
            for s in options:
                try:
                    reading = self._read_scene(s, ring, erode)
                    if reading:
                        return reading, False
                except GeoError:
                    raise
                except Exception:
                    failed = True
            return None, failed

        with ThreadPoolExecutor(10) as pool:
            results = list(pool.map(one_day, by_day.values()))
        readings = sorted((r for r, _ in results if r), key=lambda r: r["date"])
        return readings, len(by_day), sum(f for _, f in results)

    def field_health(
        self,
        lat: Optional[float] = None,
        lon: Optional[float] = None,
        boundary: Optional[Ring] = None,
        half_m: int = AREA_HALF_M,
    ) -> dict:
        """boundary is a list of (lon, lat) corners. Without it, a small area around the point is read."""
        today = date.today()
        result = {"available": False, "reason": None, "message": None, "view": "field" if boundary else "area",
                  "acres": None, "readings": [], "latest": None, "trend": "unknown"}
        try:
            if boundary:
                ring = list(boundary)
                if len(ring) > 1 and ring[0] == ring[-1]:
                    ring.pop()
                if len(ring) < 3 or _crosses(ring):
                    raise GeoError("bad_outline")
            elif lat is not None and lon is not None:
                dy = half_m / 111320
                dx = dy / math.cos(math.radians(lat))
                ring = [(lon - dx, lat - dy), (lon + dx, lat - dy), (lon + dx, lat + dy), (lon - dx, lat + dy)]
            else:
                raise GeoError("outside_india")
            south, west, north, east = INDIA
            if not all(south <= y <= north and west <= x <= east for x, y in ring):
                raise GeoError("outside_india")
            if boundary:
                acres = area_acres(ring)
                result["acres"] = round(acres, 2)
                if acres < MIN_ACRES:
                    raise GeoError("too_small")
                if acres > MAX_ACRES:
                    raise GeoError("too_large")

            key = (today, tuple((round(x, 6), round(y, 6)) for x, y in ring), bool(boundary))
            with self._lock:
                if key in self._cache:
                    return self._cache[key]

            clon = sum(p[0] for p in ring) / len(ring)
            clat = sum(p[1] for p in ring) / len(ring)
            readings, days, failed, source = [], 0, 0, None
            for name, search in (("Sentinel-2 via Earth Search", self._earth_search),
                                 ("Sentinel-2 via Microsoft Planetary Computer", self._planetary)):
                try:
                    scenes = search(clon, clat, today - timedelta(days=WINDOW_DAYS), today)
                except Exception:
                    continue
                readings, days, failed = self._readings(scenes, ring, bool(boundary))
                source = name
                if days and failed < days / 2:
                    break
            if not days or (not readings and failed):
                raise GeoError("satellite_unavailable")
            result.update(source=source, images_checked=days, images_failed=failed, window_days=WINDOW_DAYS)
            if not readings:
                raise GeoError("no_clear_view")
        except GeoError as exc:
            result.update(reason=exc.reason, message=str(exc))
            return result

        latest = dict(readings[-1])
        latest["days_old"] = (today - date.fromisoformat(latest["date"])).days
        result.update(available=True, readings=readings, latest=latest,
                      recent=latest["days_old"] <= RECENT_DAYS, trend=summarise_trend(readings, today))
        if not failed:  # a partly failed read is tried again next time
            with self._lock:
                if len(self._cache) >= 200:
                    self._cache.pop(next(iter(self._cache)))
                self._cache[key] = result
        return result


geospatial_service = GeospatialService()
