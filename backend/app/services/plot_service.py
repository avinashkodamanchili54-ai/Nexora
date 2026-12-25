"""Find a plot from its village and survey number, on this computer, with no GPS and no internet.

Outlines: APSAC (Andhra Pradesh State Applications Centre), collected by the DataMeet community.
Built by scripts/build_plots.py. This is a location aid, not a land record or proof of ownership.
Never guess: a number that is not in the map returns nothing, and every match is returned.
"""

import difflib
import math
import re
import sqlite3
import struct
from contextlib import closing
from pathlib import Path
from typing import List, Tuple

DB = Path(__file__).resolve().parents[2] / "local_data" / "ap_plots.db"
SOURCE = "APSAC, collected by DataMeet"
MAX_PLOTS = 50


class PlotsUnavailable(Exception):
    """The plot map has not been built on this computer."""


def number_key(text: str) -> str:
    """45-a, 45 A, 45\\A and 45/A are one number: 45/A."""
    return "/".join(p.lstrip("0") or "0" for p in re.findall(r"\d+|[A-Z]+", (text or "").upper()))


def number_keys(label: str) -> List[str]:
    """A plot labelled 12&13 is found by 12 and by 13. It is not subdivision 12/13."""
    return list(dict.fromkeys(k for k in map(number_key, re.split(r"[&,]", label or "")) if k))


def rings(wkb: bytes) -> List[List[Tuple[float, float]]]:
    """Outer rings of a WKB polygon or multipolygon, as (lon, lat), largest first."""
    pos, out = 0, []

    def read():
        nonlocal pos
        end = "<" if wkb[pos] else ">"
        kind, count = struct.unpack_from(end + "II", wkb, pos + 1)
        pos += 9
        extra = 0
        if kind & 0x20000000:
            raise ValueError("unexpected SRID")
        if kind & 0x80000000 or kind // 1000 in (1, 3):
            extra += 1
        kind = (kind & 0xFFFF) % 1000
        if kind == 6:
            for _ in range(count):
                read()
        elif kind == 3:
            for i in range(count):
                n = struct.unpack_from(end + "I", wkb, pos)[0]
                pos += 4
                step = 2 + extra
                v = struct.unpack_from(f"{end}{n * step}d", wkb, pos)
                pos += 8 * n * step
                if i == 0:
                    out.append([(v[j], v[j + 1]) for j in range(0, len(v), step)])
        else:
            raise ValueError(f"unexpected shape {kind}")

    read()
    return sorted(out, key=lambda r: -acres(r))


def _area_centre(ring):
    x0, y0 = ring[0]
    k = 111320 * math.cos(math.radians(y0))
    p = [((x - x0) * k, (y - y0) * 111320) for x, y in ring]
    a = cx = cy = 0.0
    for (x1, y1), (x2, y2) in zip(p, p[1:] + p[:1]):
        c = x1 * y2 - x2 * y1
        a += c; cx += (x1 + x2) * c; cy += (y1 + y2) * c
    if abs(a) < 1e-6:
        return 0.0, y0, x0
    return abs(a) / 2, y0 + cy / (3 * a) / 111320, x0 + cx / (3 * a) / k


def acres(ring) -> float:
    return _area_centre(ring)[0] / 4046.8564224


def contains(ring, lat: float, lon: float) -> bool:
    inside = False
    for (x1, y1), (x2, y2) in zip(ring, ring[1:] + ring[:1]):
        if (y1 > lat) != (y2 > lat) and lon < (x2 - x1) * (lat - y1) / (y2 - y1) + x1:
            inside = not inside
    return inside


class PlotService:
    def __init__(self, path: Path = DB) -> None:
        self.path = path

    def _rows(self, sql: str, *values) -> list:
        if not self.path.exists():
            raise PlotsUnavailable("The plot map is not on this computer. Run scripts/build_plots.py first.")
        with closing(sqlite3.connect(f"file:{self.path}?mode=ro", uri=True)) as db:
            return db.execute(sql, values).fetchall()

    def districts(self) -> List[str]:
        return [r[0] for r in self._rows("SELECT DISTINCT district FROM villages ORDER BY 1")]

    def mandals(self, district: str) -> List[str]:
        return [r[0] for r in self._rows("SELECT DISTINCT mandal FROM villages WHERE district = ? COLLATE NOCASE ORDER BY 1", district)]

    def villages(self, district: str, mandal: str) -> List[str]:
        return [r[0] for r in self._rows(
            "SELECT village FROM villages WHERE district = ? COLLATE NOCASE AND mandal = ? COLLATE NOCASE ORDER BY 1", district, mandal)]

    def search_village(self, text: str, limit: int = 15) -> List[Tuple[str, str, str]]:
        """(village, mandal, old district) in the whole state. The map has the 13 districts from before 2022, so nobody
        has to know which old district a village was in. Spelling may differ: Kolakaluru finds Kolakalur."""
        plain = lambda t: re.sub(r"[^a-z]", "", t.casefold())  # noqa: E731
        want = plain(text)
        if not want:
            return []
        rows = [(plain(v), (v, m, d)) for v, m, d in self._rows("SELECT village, mandal, district FROM villages")]
        rank = {name: 0 if name == want else 1 if name.startswith(want) or (len(name) > 3 and want.startswith(name)) else 2
                for name, _ in rows if name == want or want in name or (len(name) > 3 and want.startswith(name))}
        for name in difflib.get_close_matches(want, {n for n, _ in rows}, limit, 0.75):
            rank.setdefault(name, 3)
        hits = sorted((rank[n], -difflib.SequenceMatcher(None, n, want).ratio(), place) for n, place in rows if n in rank)
        return [place for *_, place in hits[:limit]]

    def places(self, district: str) -> List[Tuple[str, str]]:
        """(village, mandal) pairs. Most village names occur once in a district, so the mandal is rarely needed."""
        return self._rows("SELECT village, mandal FROM villages WHERE district = ? COLLATE NOCASE ORDER BY 1, 2", district)

    def at(self, lat: float, lon: float) -> List[dict]:
        """Which plots the map has at this point. Reads the whole map, so it takes several seconds: for checking only."""
        if not self.path.exists():
            raise PlotsUnavailable("The plot map is not on this computer. Run scripts/build_plots.py first.")
        out = []
        with closing(sqlite3.connect(f"file:{self.path}?mode=ro", uri=True)) as db:
            for i, label, shape in db.execute("SELECT id, label, shape FROM plots"):
                start = 13 if shape[1:5] in (b"\x03\0\0\0", b"\0\0\0\x03") else 22  # first corner of a polygon or multipolygon
                x, y = struct.unpack_from("<2d" if shape[0] else ">2d", shape, start)
                if abs(x - lon) < 0.05 and abs(y - lat) < 0.05 and any(contains(r, lat, lon) for r in rings(shape)):
                    out.append((i, label))
            return [dict(label=label, village=v, mandal=m, district=d) for i, label in out for d, m, v in db.execute(
                "SELECT DISTINCT v.district, v.mandal, v.village FROM keys k JOIN villages v ON v.id = k.village WHERE k.plot = ?", (i,))]

    def coverage(self, district: str, mandal: str, village: str, survey_number: str) -> dict:
        """Why a number may be missing: how many numbers this village has on the map, its highest, and the nearest ones."""
        rows = self._rows("SELECT DISTINCT k.key FROM keys k JOIN villages v ON v.id = k.village WHERE v.district = ? COLLATE NOCASE "
                          "AND v.mandal = ? COLLATE NOCASE AND v.village = ? COLLATE NOCASE", district, mandal, village)
        have = sorted({int(h) for (k,) in rows if (h := k.split("/")[0]).isdigit()})
        asked = number_key(survey_number).split("/")[0]
        near = sorted(sorted(have, key=lambda n: abs(n - int(asked)))[:4]) if asked.isdigit() else []
        return dict(count=len(have), highest=have[-1] if have else None, nearest=near)

    @staticmethod
    def _plot(plot_id: int, label: str, shape: bytes) -> dict:
        ring = rings(shape)[0]
        if ring[0] == ring[-1]:
            ring = ring[:-1]  # the app keeps outlines open, one point per corner
        _, lat, lon = _area_centre(ring)
        return dict(id=plot_id, label=label, acres=round(acres(ring), 2), lat=round(lat, 6), lon=round(lon, 6), boundary=ring)

    def find(self, district: str, mandal: str, village: str, survey_number: str) -> dict:
        """match: exact | parts (only its subdivisions are mapped) | whole (only the full number is mapped) | none"""
        key = number_key(survey_number)
        base = ("SELECT DISTINCT p.id, p.label, p.shape FROM plots p JOIN keys k ON k.plot = p.id JOIN villages v ON v.id = k.village "
                "WHERE v.district = ? COLLATE NOCASE AND v.mandal = ? COLLATE NOCASE AND v.village = ? COLLATE NOCASE AND ")
        where = (district, mandal, village)
        rows, match = [], "none"
        if key and key[0].isdigit():
            rows, match = self._rows(base + "k.key = ? ORDER BY p.id", *where, key), "exact"
            if not rows:
                rows, match = self._rows(base + "k.key >= ? AND k.key < ? ORDER BY p.id", *where, key + "/", key + "0"), "parts"
            if not rows and "/" in key:
                rows, match = self._rows(base + "k.key = ? ORDER BY p.id", *where, key.split("/")[0]), "whole"
        plots = []
        for i, label, shape in rows[:MAX_PLOTS]:
            plots.append(self._plot(i, label, shape))
        return dict(match=match if rows else "none", total=len(rows), plots=plots, source=SOURCE)


plot_service = PlotService()
