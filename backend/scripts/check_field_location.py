"""Check by hand that a field's map point is in the right place, and what the app reads there.

    .venv/bin/python backend/scripts/check_field_location.py

The app cannot turn a survey number into a place: it only stores the number. So you find the plot on
the official map (or stand in it with a phone) and type its point here. It does not
ask for the survey number, because it could not check it. The village name goes to OpenStreetMap and the point to the satellite search.
"""
import json
import math
import re
import sys
import urllib.parse
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app.services.geospatial_service import geospatial_service  # noqa: E402
from app.services.india_places import state_of  # noqa: E402

NEAR_KM = 5


def km(a, b):
    la1, lo1, la2, lo2 = map(math.radians, (*a, *b))
    h = math.sin((la2 - la1) / 2) ** 2 + math.cos(la1) * math.cos(la2) * math.sin((lo2 - lo1) / 2) ** 2
    return 12742 * math.asin(math.sqrt(h))


def point(text):
    m = re.fullmatch(r"\s*(-?\d+(?:\.\d+)?)\s*[, ]\s*(-?\d+(?:\.\d+)?)\s*", text)
    if not m or not (6 <= float(m[1]) <= 37.5 and 68 <= float(m[2]) <= 97.5):
        return None
    return float(m[1]), float(m[2])


def find_village(*parts):
    """Every OpenStreetMap place with this name. Drops the mandal if the full address finds nothing."""
    village, mandal, district, state = parts
    for names in ((village, mandal, district, state), (village, district, state)):
        q = urllib.parse.urlencode({"q": ", ".join(n for n in names if n), "format": "json", "limit": 5, "countrycodes": "in"})
        req = urllib.request.Request(f"https://nominatim.openstreetmap.org/search?{q}", headers={"User-Agent": "field-location-check/1.0"})
        with urllib.request.urlopen(req, timeout=15) as r:
            found = json.load(r)
        if found:
            return [((float(f["lat"]), float(f["lon"])), f["display_name"]) for f in found]
    return []


def ask_point(question, optional=False):
    while True:
        text = input(question).strip()
        if optional and not text:
            return None
        if spot := point(text):
            return spot
        print("  Write it as latitude, longitude inside India, for example 16.2430, 80.6400")


def main():
    state = input("State [Andhra Pradesh]: ").strip() or "Andhra Pradesh"
    district, mandal = input("District: ").strip(), input("Mandal: ").strip()
    village = input("Village: ").strip()
    plot = ask_point("Point of this plot from the official map or your phone (lat, lon): ")
    app = ask_point("Point shown in the Nexora app for this field (Enter to skip): ", optional=True)
    print("\n--- Result ---")
    found = state_of("", *plot)
    print(f"State at this point: {found or 'unknown'}", "OK" if found.lower() == state.lower() else f"<-- you typed {state}")
    if village:
        try:
            places = sorted((km(plot, p), name) for p, name in find_village(village, mandal, district, state))
        except Exception as exc:
            print(f"Village: could not be looked up ({type(exc).__name__})")
        else:
            if places:
                d, name = places[0]
                print(f"Village: nearest match is {d:.1f} km away", "OK" if d <= NEAR_KM else "<-- FAR, check the point or spelling")
                print("  ", name)
            else:
                print("Village: not found on OpenStreetMap (many small villages are missing), so not checked")
    if app:
        m = km(plot, app) * 1000
        print(f"App point is {m:.0f} m from the plot point", "OK" if m <= 50 else "<-- may be a different field")

    print("Reading the satellite, up to a minute...")
    lat, lon = app or plot
    r = geospatial_service.field_health(lat, lon)
    if r["available"]:
        print(f"Satellite (200 m square around the point): {json.dumps(r['latest'])} | trend {r['trend']} | {r['source']}")
    else:
        print("Satellite:", r["message"])
    print(f"See it on the map: https://www.google.com/maps?q={plot[0]},{plot[1]}&t=k")


if __name__ == "__main__":
    main()
