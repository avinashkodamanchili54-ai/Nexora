"""Make app/data/india_places.json: state outlines (about 1 km accuracy) and place names that exist in one state only.

    cd backend && ../.venv/bin/python -m scripts.build_india_places INDIA_STATES.geojson INDIAN_SUB_DISTRICTS.geojson

Both files come from https://github.com/datta07/INDIAN-SHAPEFILES (MIT licence).
"""

import json
import re
import sys
from collections import defaultdict
from pathlib import Path

OUT = Path(__file__).resolve().parents[1] / "app" / "data" / "india_places.json"
JOINED = {"Dadar & Nagar Haveli": "Dadra & Nagar Haveli and Daman & Diu", "Dadra & Nagar Haveli": "Dadra & Nagar Haveli and Daman & Diu", "Daman & Diu": "Dadra & Nagar Haveli and Daman & Diu",
          "Andaman & Nicobar": "Andaman & Nicobar Islands", "Tamilnadu": "Tamil Nadu", "Orissa": "Odisha",
          "Chhatisgarh": "Chhattisgarh", "Chattisgarh": "Chhattisgarh", "Uttrakhand": "Uttarakhand", "Pondicherry": "Puducherry", "Nct Of Delhi": "Delhi"}


def state_name(raw: str) -> str:
    name = re.sub(r"\bAnd\b", "&", raw.strip().title())
    return JOINED.get(name, name)


def simplify(points: list, tolerance: float = 0.01) -> list:
    """Douglas-Peucker without recursion. A closed ring is cut at the point farthest from its start."""
    far = max(range(len(points)), key=lambda i: (points[i][0] - points[0][0]) ** 2 + (points[i][1] - points[0][1]) ** 2)
    keep, stack = {0, far, len(points) - 1}, [(0, far), (far, len(points) - 1)]
    while stack:
        a, b = stack.pop()
        (x1, y1), (x2, y2) = points[a], points[b]
        length = ((x2 - x1) ** 2 + (y2 - y1) ** 2) ** 0.5
        best, at = 0.0, None
        for i in range(a + 1, b):
            x, y = points[i]
            away = abs((y2 - y1) * x - (x2 - x1) * y + x2 * y1 - y2 * x1) / length if length else ((x - x1) ** 2 + (y - y1) ** 2) ** 0.5
            if away > best:
                best, at = away, i
        if best > tolerance:
            keep.add(at)
            stack += [(a, at), (at, b)]
    return [[round(points[i][0], 3), round(points[i][1], 3)] for i in sorted(keep)]


def main(states_file: str, places_file: str) -> None:
    outlines = defaultdict(list)
    for feature in json.loads(Path(states_file).read_text())["features"]:
        shape = feature["geometry"]
        polygons = [shape["coordinates"]] if shape["type"] == "Polygon" else shape["coordinates"]
        for polygon in polygons:
            ring = simplify([p[:2] for p in polygon[0]])
            if len(ring) >= 4:
                outlines[state_name(feature["properties"]["STNAME"])].append(ring)
    found = defaultdict(set)
    for feature in json.loads(Path(places_file).read_text())["features"]:
        p = feature["properties"]
        for name in (p["dtname"], p["sdtname"]):
            clean = re.sub(r"\s+", " ", re.sub(r"[^a-z ]", " ", (name or "").lower())).strip()
            if len(clean) >= 4:
                found[clean].add(state_name(p["stname"]))
    names = {n: next(iter(s)) for n, s in sorted(found.items()) if len(s) == 1}
    unknown = set(names.values()) - set(outlines)
    if unknown:
        raise SystemExit(f"Two spellings of a state: {unknown}")
    OUT.write_text(json.dumps({"outlines": outlines, "places": names}, separators=(",", ":")))
    print(f"{len(outlines)} states, {len(names)} places, {OUT.stat().st_size // 1024} KB")


if __name__ == "__main__":
    main(*sys.argv[1:3])
