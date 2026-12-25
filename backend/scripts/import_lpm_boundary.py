"""Turn an LPM file into a field boundary.

    cd backend && ../.venv/bin/python scripts/import_lpm_boundary.py <file> [--field <field_id>]
    cd backend && ../.venv/bin/python scripts/import_lpm_boundary.py <file> --dry-run

This reads a *file* that already carries coordinates and writes the outline onto the field. It
takes KML, KMZ, GeoJSON, and a georeferenced PDF or GeoTIFF.

**Why a file, and not the survey number.** Coordinates cannot be computed from a survey number.
There is no formula: the shape of parcel 123/4A is a fact recorded on a map, and turning the number
into a shape is a lookup in a cadastral dataset. This app has no such dataset and no connection to
one - the geometry lives in the state revenue system, which does not publish an open interface for
it. So the survey number identifies which parcel you mean, and a map file is what carries where it
is. Those are two different things and no amount of code joins them.

An LPM from the resurvey is tied to CORS ground stations, so it does carry real coordinates. An old
FMB sketch does not: it is drawn to scale but to no datum, and a scan of one is a picture, not a
map. If the file you have is a plain scan, this script will say so rather than invent a position
for it.

Everything is checked before anything is written, and --dry-run writes nothing at all.
"""

import argparse
import json
import math
import re
import sys
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.data.store import DatabaseUnavailable, database  # noqa: E402

# India's bounding box. A parcel outside it means the file is in another datum, or the axes are
# swapped, and writing it would put the farmer's field in the sea.
INDIA = {"lon": (68.0, 98.0), "lat": (6.0, 38.0)}
MIN_CORNERS = 4
EARTH_M = 6371008.8


class CannotRead(Exception):
    """The file carries no usable coordinates. Said plainly, never guessed around."""


# --- readers, one per kind of file ----------------------------------------------------

def _from_kml(text: str) -> list:
    """KML <coordinates> is 'lon,lat[,alt]' separated by whitespace."""
    root = ET.fromstring(text)
    best: list = []
    for node in root.iter():
        if not node.tag.endswith("coordinates") or not (node.text or "").strip():
            continue
        ring = []
        for token in node.text.split():
            parts = token.split(",")
            if len(parts) >= 2:
                ring.append((float(parts[0]), float(parts[1])))
        if len(ring) > len(best):
            best = ring
    if not best:
        raise CannotRead("the KML holds no <coordinates>")
    return best


def _from_geojson(text: str) -> list:
    data = json.loads(text)

    def rings(node):
        if isinstance(node, dict):
            if node.get("type") == "Polygon" and node.get("coordinates"):
                yield node["coordinates"][0]
            elif node.get("type") == "MultiPolygon":
                for poly in node["coordinates"]:
                    yield poly[0]
            for value in node.values():
                yield from rings(value)
        elif isinstance(node, list):
            for value in node:
                yield from rings(value)

    found = [r for r in rings(data) if r]
    if not found:
        raise CannotRead("the GeoJSON holds no polygon")
    biggest = max(found, key=len)
    return [(float(p[0]), float(p[1])) for p in biggest if len(p) >= 2]


def _from_kmz(path: Path) -> list:
    with zipfile.ZipFile(path) as archive:
        names = [n for n in archive.namelist() if n.lower().endswith(".kml")]
        if not names:
            raise CannotRead("the KMZ holds no .kml")
        return _from_kml(archive.read(names[0]).decode("utf-8", "replace"))


def _from_geo_raster(path: Path) -> list:
    """A georeferenced PDF or GeoTIFF: take its footprint and reproject to lon/lat.

    This is the whole sheet's extent, not the parcel drawn on it. It is offered because it tells
    you at once whether the file is georeferenced at all, and gives a position to check. It is not
    the parcel outline, and the script says so rather than passing it off as one.
    """
    import rasterio
    from rasterio.warp import transform as warp

    try:
        src = rasterio.open(path)
    except Exception as exc:
        # A plain scan, or a PDF that is only pictures, cannot be opened as a map at all. Say what
        # that means rather than passing the library's error to a farmer.
        raise CannotRead(
            "it could not be opened as a map. A photograph or a plain scan of an FMB sketch is a "
            "picture: it carries no coordinates, and none can be worked out from it. A "
            "georeferenced PDF from the resurvey opens here; this one did not."
        ) from exc
    with src:
        if not src.crs:
            raise CannotRead("the file carries no coordinate system, so it is a picture of a map "
                             "rather than a map. A plain scan of an FMB sketch looks like this.")
        bounds = src.bounds
        corners = [(bounds.left, bounds.bottom), (bounds.left, bounds.top),
                   (bounds.right, bounds.top), (bounds.right, bounds.bottom)]
        xs, ys = warp(src.crs, "EPSG:4326", [c[0] for c in corners], [c[1] for c in corners])
        return list(zip(xs, ys))


READERS = {
    ".kml": lambda p: _from_kml(p.read_text(encoding="utf-8", errors="replace")),
    ".kmz": _from_kmz,
    ".geojson": lambda p: _from_geojson(p.read_text(encoding="utf-8", errors="replace")),
    ".json": lambda p: _from_geojson(p.read_text(encoding="utf-8", errors="replace")),
    ".pdf": _from_geo_raster,
    ".tif": _from_geo_raster,
    ".tiff": _from_geo_raster,
}


# --- checks ----------------------------------------------------------------------------

def area_acres(ring: list) -> float:
    """Area on the ground, by the shoelace formula on a local flat projection.

    A field is small enough that the earth's curvature across it does not matter; what does matter
    is that a degree of longitude is shorter than a degree of latitude, so the longitudes are
    scaled by cos(latitude) before the area is taken.
    """
    if len(ring) < 3:
        return 0.0
    lat0 = math.radians(sum(p[1] for p in ring) / len(ring))
    pts = [(math.radians(lon) * math.cos(lat0) * EARTH_M, math.radians(lat) * EARTH_M)
           for lon, lat in ring]
    total = 0.0
    for i in range(len(pts)):
        x1, y1 = pts[i]
        x2, y2 = pts[(i + 1) % len(pts)]
        total += x1 * y2 - x2 * y1
    return abs(total) / 2.0 / 4046.8564224


def check(ring: list) -> list:
    """Everything wrong with this outline, in plain words. Empty means it is usable."""
    problems = []
    if len(ring) < MIN_CORNERS:
        problems.append(f"it has {len(ring)} corners and {MIN_CORNERS} are needed")
    outside = [p for p in ring
               if not (INDIA["lon"][0] <= p[0] <= INDIA["lon"][1]
                       and INDIA["lat"][0] <= p[1] <= INDIA["lat"][1])]
    if outside:
        swapped = all(INDIA["lon"][0] <= p[1] <= INDIA["lon"][1]
                      and INDIA["lat"][0] <= p[0] <= INDIA["lat"][1] for p in ring)
        problems.append(
            f"{len(outside)} of {len(ring)} corners fall outside India"
            + (" - the file looks like it lists lat,lon where lon,lat was expected"
               if swapped else " - the file may be in another datum"))
    if not problems:
        acres = area_acres(ring)
        if acres < 0.02:
            problems.append(f"it encloses {acres:.3f} acres, which is too small to be a field")
        elif acres > 500:
            problems.append(f"it encloses {acres:.0f} acres, which is far too large for one parcel")
    return problems


def tidy(ring: list) -> list:
    """Drop a repeated closing point and any duplicate neighbours; the store closes the ring."""
    out = []
    for point in ring:
        if not out or (abs(point[0] - out[-1][0]) > 1e-9 or abs(point[1] - out[-1][1]) > 1e-9):
            out.append((round(point[0], 7), round(point[1], 7)))
    if len(out) > 1 and abs(out[0][0] - out[-1][0]) < 1e-9 and abs(out[0][1] - out[-1][1]) < 1e-9:
        out.pop()
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description="Import an LPM file as a field boundary.")
    parser.add_argument("file", help="the LPM: .kml, .kmz, .geojson, .pdf or .tif")
    parser.add_argument("--field", default="", help="field_id; the only field when there is one")
    parser.add_argument("--dry-run", action="store_true", help="read and check, write nothing")
    args = parser.parse_args()

    path = Path(args.file).expanduser()
    if not path.exists():
        print(f"No such file: {path}")
        return 1
    reader = READERS.get(path.suffix.lower())
    if reader is None:
        print(f"Cannot read {path.suffix} files. This takes: {', '.join(sorted(READERS))}")
        return 1

    try:
        ring = tidy(reader(path))
    except CannotRead as exc:
        print(f"\n{path.name}: {exc}")
        print("\nNothing was written. A file without coordinates cannot be given any.")
        return 1
    except Exception as exc:
        print(f"\n{path.name} could not be read ({type(exc).__name__}: {exc}).")
        return 1

    print(f"\n{path.name}")
    print(f"  corners read   {len(ring)}")
    if ring:
        lons = [p[0] for p in ring]
        lats = [p[1] for p in ring]
        print(f"  centre         {sum(lats)/len(lats):.6f}, {sum(lons)/len(lons):.6f}")
        print(f"  encloses       {area_acres(ring):.3f} acres")
    if path.suffix.lower() in (".pdf", ".tif", ".tiff"):
        print("  note           this is the whole sheet's extent, not the parcel drawn on it.")
        print("                 Use it to confirm the file is georeferenced, then trace the")
        print("                 parcel itself; do not treat it as the field outline.")

    problems = check(ring)
    if problems:
        print("\nThis outline is not usable:")
        for problem in problems:
            print(f"  - {problem}")
        print("\nNothing was written.")
        return 1
    print("  checks         passed")

    if args.dry_run:
        print("\n--dry-run: nothing was written.")
        return 0

    try:
        with database() as run:
            if args.field:
                rows = run("SELECT field_id, name FROM public.fields WHERE field_id = %s", args.field)
            else:
                rows = run("SELECT field_id, name FROM public.fields ORDER BY created_at")
            if not rows:
                print("\nNo such field." if args.field else "\nNo fields are saved yet.")
                return 1
            if len(rows) > 1:
                print("\nSeveral fields are saved. Say which with --field:")
                for row in rows:
                    print(f"  {row['field_id']}  {row['name']}")
                return 1
            field = rows[0]
            print(f"\nField: {field['name'] or field['field_id']}")
            if input("  Write this outline to it? (yes/no): ").strip().lower() not in ("y", "yes"):
                print("Not written. Nothing was changed.")
                return 0
            centre_lat = sum(p[1] for p in ring) / len(ring)
            centre_lon = sum(p[0] for p in ring) / len(ring)
            run("""UPDATE public.fields
                   SET boundary = %s, center_lat = %s, center_lon = %s,
                       acreage = COALESCE(acreage, %s), updated_at = now()
                   WHERE field_id = %s""",
                json.dumps([[lon, lat] for lon, lat in ring]), centre_lat, centre_lon,
                round(area_acres(ring), 3), field["field_id"])
    except DatabaseUnavailable as exc:
        print(f"\nThe database could not be reached ({exc}). Nothing was written.")
        return 1

    print("\nWritten. Satellite field health can now run on this field.")
    print("Check it against what you see on the ground before trusting a reading from it.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
