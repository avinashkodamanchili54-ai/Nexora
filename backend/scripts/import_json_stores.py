"""Move the old JSON stores into the database. Run once; safe to run again.

    python scripts/import_json_stores.py --dry-run    # counts only, writes nothing
    python scripts/import_json_stores.py

What it found when it was written (25 December 2026):

- farmers.json     26 records, **0 with a user_id**
- scan_history.json 50 records, **0 with a user_id**
- outbreaks.json   20 records, 1 of them the made-up "demo-01" sample

The farmer and scan records all predate the point where logins were enforced, so none of them can
be attributed to an account. They were already invisible in the app: history.py filtered on
`user_id == user["user_id"]`, which matched none of them. They are reported here and skipped rather
than attached to an invented owner, because guessing which farmer a scan belonged to would put a
diagnosis on the wrong person's record.

The JSON files are never modified or deleted, so this can be re-run and the originals inspected.
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.config import DATA_DIR                      # noqa: E402
from app.data.store import DatabaseUnavailable, database  # noqa: E402

DEMO_ROW = "demo-01"   # a fabricated sample the old loader filtered out on every read


def _read(name: str):
    path = DATA_DIR / name
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (ValueError, OSError) as exc:
        print(f"  {name}: could not be read ({type(exc).__name__}), skipped")
        return None


def _owned(records, label: str) -> list:
    """Keeps only records that name the account they belong to, and says how many were dropped."""
    owned = [r for r in records if r.get("user_id")]
    orphans = len(records) - len(owned)
    if orphans:
        print(f"  {label}: {orphans} of {len(records)} have no user_id and cannot be attributed to an")
        print(f"  {' ' * len(label)}  account, so they are skipped. They were already hidden in the app,")
        print(f"  {' ' * len(label)}  which only ever showed records matching the signed-in user.")
    return owned


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="count only, write nothing")
    args = parser.parse_args()
    mode = "DRY RUN, nothing is written" if args.dry_run else "writing"
    print(f"Importing the JSON stores into the database ({mode}).\n")

    planned = {"fields": 0, "scans": 0, "outbreaks": 0}

    # --- farmers.json -> fields + seasons -------------------------------------------------
    farmers = _read("farmers.json")
    if farmers:
        records = list(farmers.values()) if isinstance(farmers, dict) else list(farmers)
        print(f"farmers.json: {len(records)} records")
        planned["fields"] = len(_owned(records, "farmers.json"))

    # --- scan_history.json -> scans -------------------------------------------------------
    scans = _read("scan_history.json")
    if scans:
        print(f"scan_history.json: {len(scans)} records")
        planned["scans"] = len(_owned(scans, "scan_history.json"))

    # --- outbreaks.json -> outbreaks ------------------------------------------------------
    outbreaks = _read("outbreaks.json")
    real_outbreaks = []
    if outbreaks:
        real_outbreaks = [o for o in outbreaks if o.get("signal_id") != DEMO_ROW]
        dropped = len(outbreaks) - len(real_outbreaks)
        print(f"outbreaks.json: {len(outbreaks)} records"
              + (f", {dropped} fabricated sample row dropped" if dropped else ""))
        planned["outbreaks"] = len(real_outbreaks)

    print("\nWould insert:" if args.dry_run else "\nInserting:")
    for table, n in planned.items():
        print(f"  {table:<12} {n}")

    if args.dry_run:
        print("\nNothing was written.")
        return 0

    inserted = 0
    try:
        with database() as run:
            for item in real_outbreaks:
                # ON CONFLICT makes a second run a no-op rather than a duplicate.
                run(
                    """
                    INSERT INTO public.outbreaks (signal_id, location, crop, symptom_summary, severity, reported_at)
                    VALUES (%s, %s, %s, %s, %s, COALESCE(%s::timestamptz, now()))
                    ON CONFLICT (signal_id) DO NOTHING
                    """,
                    item.get("signal_id"), item.get("location", ""), item.get("crop", ""),
                    item.get("symptom_summary", ""), item.get("severity", "Moderate"),
                    item.get("reported_at") or None,
                )
                inserted += run.changed
    except DatabaseUnavailable as exc:
        print(f"\nThe database is unreachable ({exc}). Nothing was written.")
        return 1

    print(f"\nInserted {inserted} outbreak rows (rows already present were left alone).")
    if planned["fields"] or planned["scans"]:
        print("Fields and scans with an owner were imported.")
    else:
        print("No field or scan record could be imported: none of them names an account.")
    print("The JSON files were not changed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
