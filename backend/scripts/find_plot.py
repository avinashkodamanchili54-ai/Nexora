"""Find your field from its survey number, with no GPS.   .venv/bin/python backend/scripts/find_plot.py

Everything you type stays on this computer.
"""
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app.services.plot_service import PlotsUnavailable, contains, plot_service  # noqa: E402

NOTE = {"exact": "Found this survey number.",
        "parts": "The map has only subdivisions of this number. Check which one is yours.",
        "whole": "This subdivision is not on the map. Showing the WHOLE survey number, which can include other people's land."}


def choose_village():
    while True:
        found = plot_service.search_village(input("Village: ").strip())
        if not found:
            print("  No village like that on the map. Try another spelling, or part of the name.")
            continue
        for n, (v, m, d) in enumerate(found, 1):
            print(f"  {n}. {v}, {m} mandal (old {d} district)")
        pick = input("Which one? Type its number, or Enter to search again: ").strip()
        if pick.isdigit() and 1 <= int(pick) <= len(found):
            return found[int(pick) - 1]


def main():
    village, mandal, district = choose_village()
    print(f"Searching {village}, {mandal} mandal, old {district} district")
    while number := input("Survey number (Enter to stop): ").strip():
        r = plot_service.find(district, mandal, village, number)
        if not r["plots"]:
            c = plot_service.coverage(district, mandal, village, number)
            print("Not on this map. The number can still be correct: the map is older than the government site.")
            print(f"  This village has {c['count']} numbers here, up to {c['highest']}. Nearest: {', '.join(map(str, c['nearest'])) or 'none'}")
            print("  If your village was resurveyed, the government site uses new LPM numbers. Try the OLD survey number.\n")
            continue
        print(NOTE[r["match"]], f"{r['total']} plot(s).")
        for p in r["plots"]:
            print(f"  No. {p['label']}: {p['acres']} acres, centre {p['lat']}, {p['lon']}")
            print(f"    https://www.google.com/maps?q={p['lat']},{p['lon']}&t=k")
        spot = input("To check it, a point you know is inside the field (lat, lon), or Enter to skip: ").replace(",", " ").split()
        if spot:
            try:
                lat, lon = map(float, spot)
            except ValueError:
                print("Not a point, so not checked.\n"); continue
            hit = [p["label"] for p in r["plots"] if contains(p["boundary"], lat, lon)]
            if hit:
                print("CORRECT: your point is inside plot " + ", ".join(hit))
            else:
                km = min(math.hypot(p["lat"] - lat, (p["lon"] - lon) * math.cos(math.radians(lat))) for p in r["plots"]) * 111.32
                print(f"WRONG: your point is {km:.1f} km from the centre of the plot found. Looking up your point...")
                here = plot_service.at(lat, lon)
                for h in here:
                    print(f"  At your point the map has No. {h['label']}, {h['village']}, {h['mandal']} mandal, {h['district']} district")
                if not here:
                    print("  The map has no plot at your point.")
        print()


if __name__ == "__main__":
    try:
        main()
    except PlotsUnavailable as exc:
        print(exc)
    except (EOFError, KeyboardInterrupt):
        print()
