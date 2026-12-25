"""Enter a field's land record: survey number, subdivision, LPM number and the rest.

    cd backend && ../.venv/bin/python scripts/enter_land_record.py

It asks for each part, shows you everything before it saves, and saves nothing until you say yes.
Blank is always allowed: a part you do not know is left empty rather than guessed at.

**What this does and does not give you.** A survey number with its subdivision identifies a parcel
in the revenue register. It is identity - which parcel, whose paperwork, what the register says the
extent is. It is not geometry. It carries no coordinates, and it cannot place your field on a
satellite image:

  - The recorded extent is the legal extent. After generations of informal partition, bund shifts
    and unrecorded sale, it routinely differs from what is actually under your crop.
  - Traditional FMB sketches are drawn to scale but are not geo-referenced, so putting one on a map
    means stretching it onto control points, which adds error of its own.
  - Only an LPM from the resurvey, tied to CORS ground stations, carries real coordinates - and
    only for villages that have actually been resurveyed.

Sentinel-2 reads the ground in 10 metre pixels. One acre is about 40 of them. A boundary that is
15 metres out does not blur the reading, it measures your neighbour's crop and the road. So the
boundary still has to be walked or drawn, whatever the register says. This script records the
paperwork and then tells you exactly what is still missing.
"""

import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.data.store import DatabaseUnavailable, database  # noqa: E402

SURVEY = re.compile(r"^[0-9]{1,5}(/[0-9A-Za-z-]{1,8})?$")
SUBDIVISION = re.compile(r"^[0-9A-Za-z][0-9A-Za-z\-/]{0,9}$")
LPM = re.compile(r"^[0-9A-Za-z][0-9A-Za-z\-/]{0,19}$")


def ask(label: str, note: str = "", pattern: re.Pattern = None, required: bool = False) -> str:
    """One question. Blank means not known, and is kept as not known."""
    while True:
        if note:
            print(f"  ({note})")
        value = input(f"  {label}: ").strip()
        if not value:
            if required:
                print("    This one is needed. Please enter it.\n")
                continue
            return ""
        if pattern and not pattern.match(value):
            print("    That does not look right. Please check it and type it again.\n")
            continue
        return value


def choose_field(run) -> dict:
    fields = run("""SELECT f.field_id, f.name, f.district, f.land,
                           jsonb_array_length(COALESCE(f.boundary,'[]')) AS corners
                    FROM public.fields f ORDER BY f.created_at""")
    if not fields:
        print("No fields are saved yet. Save a field first, then record its land details.")
        return {}
    if len(fields) == 1:
        only = fields[0]
        print(f"\nField: {only['name'] or only['field_id']}")
        return only
    print("\nWhich field?")
    for i, f in enumerate(fields, 1):
        mark = " (land already recorded)" if f["land"] else ""
        print(f"  {i}. {f['name'] or f['field_id']}{mark}")
    while True:
        picked = input("  number: ").strip()
        if picked.isdigit() and 1 <= int(picked) <= len(fields):
            return fields[int(picked) - 1]
        print("    Please type one of the numbers above.")


def main() -> int:
    print(__doc__.split("**What this does")[0].strip())
    print("\n" + "-" * 72)

    try:
        with database() as run:
            field = choose_field(run)
            if not field:
                return 1
            if field["land"]:
                print("\nThis field already has a land record:")
                print("  " + json.dumps(field["land"], indent=2, ensure_ascii=False).replace("\n", "\n  "))
                if input("\n  Replace it? (yes/no): ").strip().lower() not in ("y", "yes"):
                    print("Left as it was. Nothing was changed.")
                    return 0

            # Every one of these is asked because a survey number is unique only inside a
            # revenue village: survey 123 exists in every village in the state. The village names
            # it, and mandal, district and state are what make the village name unambiguous.
            # Nothing is asked that does not help identify the parcel.
            print("\nWhere the land is. Leave anything blank if you do not know it.\n")
            land = {
                "state": ask("state", "e.g. Andhra Pradesh"),
                "district": ask("district", "e.g. Srikakulam"),
                "mandal": ask("mandal / taluk", "the revenue mandal, e.g. Tekkali"),
                "village": ask("revenue village", "the revenue village, which can differ from the "
                                                  "habitation you live in"),
            }

            print("\nThe register entry.\n")
            land["survey_no"] = ask("survey number", "digits, e.g. 123 or 123/2",
                                    SURVEY, required=True)
            land["subdivision"] = ask("subdivision", "e.g. 4A. Blank if the survey number is not "
                                                     "subdivided", SUBDIVISION)
            land["lpm_no"] = ask("LPM number", "from the Land Parcel Map, if your village has been "
                                               "resurveyed. Blank if you do not have one", LPM)
            land["told_by_farmer_not_verified"] = True

            print("\n" + "-" * 72)
            print("This is what will be saved. Nothing has been written yet.\n")
            for key, value in land.items():
                if value not in ("", None, False):
                    print(f"  {key:<28} {value}")
            missing = [k for k in ("state", "district", "mandal", "village", "subdivision",
                                   "lpm_no") if not land.get(k)]

            if missing:
                print(f"\n  left blank: {', '.join(missing)}")

            if input("\n  Save this to the field? (yes/no): ").strip().lower() not in ("y", "yes"):
                print("Not saved. Nothing was changed.")
                return 0

            run("UPDATE public.fields SET land = %s, updated_at = now() WHERE field_id = %s",
                json.dumps(land, ensure_ascii=False), field["field_id"])
            print("\nSaved.")

            print("\n" + "-" * 72)
            print("What this gives you, and what it does not:\n")
            print("  The parcel is now identified. You can quote it on an expert case, match it")
            print("  against your passbook, and prove which plot you mean.")
            print()
            if land.get("lpm_no"):
                print("  You recorded an LPM number from the resurvey. Those maps are tied to CORS")
                print("  ground stations, so a geo-referenced boundary for this parcel may exist in")
                print("  the revenue department's own records. This app cannot fetch it - nothing")
                print("  here talks to that system - so the outline below is still needed.")
            else:
                print("  It gives no boundary. A survey number names a parcel in a register; it")
                print("  carries no coordinates, and an old FMB sketch is not geo-referenced.")
            print()
            if field["corners"] >= 4:
                print(f"  This field already has an outline of {field['corners']} corners, so")
                print("  satellite field health can run on it.")
            else:
                print("  This field still has no outline, so satellite field health cannot run on")
                print("  it. Walk the boundary or draw it on the farm page. At 10 metres a pixel,")
                print("  a boundary 15 metres out measures the next field, not yours.")
    except DatabaseUnavailable as exc:
        print(f"\nThe database could not be reached ({exc}). Nothing was saved.")
        return 1
    except (KeyboardInterrupt, EOFError):
        print("\nStopped. Nothing was saved.")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
