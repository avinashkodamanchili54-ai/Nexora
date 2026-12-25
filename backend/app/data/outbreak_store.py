"""Outbreak signals farmers report. Replaces local_data/outbreaks.json.

The old file kept a made-up sample row ("demo-01") that the loader filtered out on every read so it
was never shown as a real report. The import script drops it too, but the filter is kept here as
well: a fabricated outbreak shown to farmers as a real one is bad enough to be worth guarding twice,
and this is the only guard that still holds if a row is ever inserted by hand.
"""

import uuid
from typing import Dict, List, Optional

from app.data.store import database

KEPT = 25
DEMO_ROW = "demo-01"   # a fabricated sample that must never be shown as a real report

COLUMNS = "signal_id, user_id, location, crop, symptom_summary, severity, reported_at"


def list_outbreaks(limit: int = KEPT) -> List[Dict]:
    with database() as run:
        rows = run(
            f"""SELECT {COLUMNS} FROM public.outbreaks WHERE signal_id <> %s
                ORDER BY reported_at DESC LIMIT %s""",
            DEMO_ROW, max(1, min(limit, KEPT)),
        )
    return [_shape(r) for r in rows]


def add_outbreak(location: str, crop: str, symptom_summary: str, severity: str = "Moderate",
                 user_id: Optional[str] = None) -> Dict:
    signal_id = uuid.uuid4().hex[:8]
    with database() as run:
        rows = run(
            f"""INSERT INTO public.outbreaks (signal_id, user_id, location, crop, symptom_summary, severity)
                VALUES (%s, %s, %s, %s, %s, %s) RETURNING {COLUMNS}""",
            signal_id, user_id, location.strip(), crop.strip(), symptom_summary.strip(), severity.strip(),
        )
    return _shape(rows[0])


def _shape(row: Dict) -> Dict:
    item = dict(row)
    item["reported_at"] = row["reported_at"].isoformat() if row.get("reported_at") else ""
    return item
