"""Shows what is actually recorded for each field, and what the API reports on top of it.

Read-only: it opens the database, prints, and writes nothing.

It exists because the two can differ. A field with no acreage still comes back from /api/farmers as
2.5 acres, and the dashboard shows 1, because neither the schema nor the page can say "not
recorded". This prints the stored value and the reported value side by side so the invented ones
are obvious.

    cd backend && ../.venv/bin/python scripts/check_field_records.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.data import field_store                      # noqa: E402
from app.data.store import DatabaseUnavailable, database  # noqa: E402


def _show(label: str, stored, reported=None) -> None:
    """One line per attribute. 'not recorded' is said plainly rather than filled in."""
    shown = "not recorded" if stored in (None, "", []) else stored
    mark = ""
    if reported is not None and (stored in (None, "", [])) and reported not in (None, "", []):
        mark = f"   <- the API reports {reported!r}, which nobody entered"
    print(f"    {label:<16} {shown}{mark}")


def main() -> int:
    try:
        with database() as run:
            users = run("SELECT user_id FROM public.users ORDER BY user_id")
            rows = run("""SELECT f.field_id, f.user_id, f.name, f.district, f.acreage,
                                 f.center_lat, f.center_lon,
                                 COALESCE(f.boundary, '[]'::jsonb) AS boundary,
                                 s.crop, s.sowing_date
                          FROM public.fields f
                          LEFT JOIN public.seasons s ON s.field_id = f.field_id
                          ORDER BY f.created_at""")
            scans = run("SELECT count(*) AS n FROM public.scans")[0]["n"]
            refused = run("SELECT count(*) AS n FROM public.scans WHERE block_reason IS NOT NULL")[0]["n"]
            actions = run("SELECT count(*) AS n FROM public.agent_actions")[0]["n"]
            writes = run("SELECT count(*) AS n FROM public.agent_actions WHERE writes")[0]["n"]
    except DatabaseUnavailable as exc:
        print(f"The database could not be reached ({exc}). Nothing was read.")
        return 1

    print(f"accounts: {len(users)}   fields: {len(rows)}   scans: {scans} "
          f"({refused} refused by the capture gate)")
    print(f"agent tool calls recorded: {actions} ({writes} of them writes)\n")

    if not rows:
        print("No fields are saved. Satellite field health has nothing to measure.")
        return 0

    for row in rows:
        corners = len(row["boundary"] or [])
        print(f"  {row['name'] or '(unnamed)'}   [{row['field_id']}]")
        _show("district", row["district"])
        _show("crop", row["crop"])
        _show("sowing date", row["sowing_date"])
        _show("acreage", row["acreage"], reported=2.5)   # routers/farmers.py falls back to 2.5
        _show("centre", None if row["center_lat"] is None
              else f"{row['center_lat']:.5f}, {row['center_lon']:.5f}")
        _show("boundary", f"{corners} corners" if corners else None)

        usable, why = field_store.usable_for_prediction({
            "boundary": row["boundary"],
            "season": {"crop": row["crop"], "sowing_date": row["sowing_date"]},
        })
        print(f"    {'satellite':<16} {'can be measured' if usable else 'CANNOT be measured: ' + why}")
        print()

    print("A field needs a drawn boundary and a sowing date before field health can run on it.")
    print("A survey number cannot supply either: it identifies a parcel in the register, not a shape.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
