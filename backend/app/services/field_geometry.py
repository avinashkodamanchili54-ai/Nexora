"""Turning one point and a number of acres into an outline a satellite reading can use.

**This makes an approximation, and the app must never present it as a measurement.**

On a phone call there is no map and no screen. The farmer can say a survey number and say how many
acres are his, and nothing more. From that we know roughly *where* (the middle of the survey
number's area, which is land belonging to several people) and exactly *how much* (what he says he
farms). A circle of the right area around that point is the honest best guess, and it is a guess:

  - The middle of a survey number is not the middle of his plot. A survey number can hold a dozen
    holdings, so the point can be a hundred metres from his crop.
  - Fields are not round. A real plot is a quadrilateral along a bund; a circle of the same area
    covers ground the farmer does not farm and misses ground he does.
  - Sentinel-2 reads in 10 m pixels, so a 0.5 acre circle is about five pixels across. Being 50 m
    out does not blur the reading - it reads somebody else's crop instead.

So every outline made here is stored with `source: "circle_from_acres"`, and anything that reads it
must say the location is approximate until the farmer has drawn or walked the real boundary. The
circle earns its place by making a field *monitorable at all* from a phone call, not by being right.
"""

import math
from typing import List, Tuple

SQUARE_METRES_PER_ACRE = 4046.8564224
METRES_PER_DEGREE_LAT = 111_320.0
CORNERS = 16          # enough that the area error from using straight edges is under 1%
MIN_ACRES = 0.05      # smaller than this is not a field, it is a mistake
MAX_ACRES = 500.0
SOURCE = "circle_from_acres"


def radius_metres(acres: float) -> float:
    """The radius of a circle whose area is this many acres."""
    return math.sqrt(acres * SQUARE_METRES_PER_ACRE / math.pi)


def circle(lat: float, lon: float, acres: float, corners: int = CORNERS) -> List[Tuple[float, float]]:
    """An outline of `acres` acres centred on the point, as [lon, lat] pairs, open (no repeated end).

    Longitude degrees shrink towards the poles, so they are divided by cos(latitude); without that
    a field in Andhra Pradesh comes out noticeably oval and its area is wrong by about 5%.
    """
    if not (MIN_ACRES <= acres <= MAX_ACRES):
        raise ValueError(f"acres must be between {MIN_ACRES} and {MAX_ACRES}")
    if not (-90.0 < lat < 90.0) or not (-180.0 <= lon <= 180.0):
        raise ValueError("centre is not a real place")
    radius = radius_metres(acres)
    # A straight-edged polygon through the circle's points is smaller than the circle, so the radius
    # is pushed out until the polygon's own area is the area asked for.
    radius *= math.sqrt((2 * math.pi / corners) / math.sin(2 * math.pi / corners))
    per_lon = METRES_PER_DEGREE_LAT * math.cos(math.radians(lat))
    if per_lon < 1.0:          # at the poles longitude stops meaning anything
        raise ValueError("centre is too close to a pole")
    ring = []
    for i in range(corners):
        angle = 2 * math.pi * i / corners
        ring.append((round(lon + radius * math.cos(angle) / per_lon, 7),
                     round(lat + radius * math.sin(angle) / METRES_PER_DEGREE_LAT, 7)))
    return ring


def area_acres(ring) -> float:
    """The area of an outline of [lon, lat] pairs, in acres.

    The shoelace formula on a flat local projection: a field is small enough that the curve of the
    earth across it does not matter, but the shortening of longitude does.
    """
    points = [(float(p[0]), float(p[1])) for p in ring]
    if len(points) < 3:
        return 0.0
    lat0 = math.radians(sum(p[1] for p in points) / len(points))
    flat = [(math.radians(lon) * math.cos(lat0) * 6_371_008.8,
             math.radians(lat) * 6_371_008.8) for lon, lat in points]
    total = 0.0
    for i in range(len(flat)):
        x1, y1 = flat[i]
        x2, y2 = flat[(i + 1) % len(flat)]
        total += x1 * y2 - x2 * y1
    return abs(total) / 2.0 / SQUARE_METRES_PER_ACRE
