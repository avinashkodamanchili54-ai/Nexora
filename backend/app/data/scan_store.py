"""Leaf scans, including the ones the capture gate refused.

Replaces local_data/scan_history.json and the second copy the browser kept in localStorage. The two
could disagree, and the browser's copy outlived logout.

A refused photo is stored too, with its block_reason and no diagnosis. The share of scans refused is
how anyone can tell whether the capture gate is set right; throwing them away would hide that.
"""

import json
import uuid
from typing import Dict, List, Optional

from app.data.store import database

SCANS_KEPT = 50  # for each farmer

COLUMNS = (
    "scan_id, user_id, field_id, created_at, filename, crop_mode, crop_name, disease_id, "
    "disease_name, confidence, severity, language, model_mode, quality_score, block_reason, "
    "top_candidates, expert_status, verified_disease_id, follow_up_note"
)
CHECKED = COLUMNS + ", answers, verdict"   # what the farmer saw, added after the photo


def new_id() -> str:
    return uuid.uuid4().hex[:8]


def add_scan(
    user_id: str,
    scan_id: Optional[str] = None,
    field_id: Optional[str] = None,
    filename: str = "",
    crop_mode: str = "paddy",
    crop_name: str = "",
    disease_id: Optional[str] = None,
    disease_name: Optional[str] = None,
    confidence: Optional[float] = None,
    severity: str = "",
    language: str = "en",
    model_mode: str = "",
    quality_score: Optional[int] = None,
    block_reason: Optional[str] = None,
    top_candidates: Optional[list] = None,
) -> str:
    """Stores one scan and prunes this farmer's oldest beyond SCANS_KEPT. Returns the scan id."""
    scan_id = scan_id or new_id()
    with database() as run:
        run(
            f"""
            INSERT INTO public.scans ({COLUMNS})
            VALUES (%s, %s, %s, now(), %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
            ON CONFLICT (scan_id) DO NOTHING
            """,
            scan_id, user_id, field_id, filename, crop_mode, crop_name, disease_id, disease_name,
            confidence, severity, language, model_mode, quality_score, block_reason,
            json.dumps(top_candidates or []), "Pending Review", None, None,
        )
        # Keep the newest SCANS_KEPT for this farmer only; other farmers' rows are untouched.
        run(
            """
            DELETE FROM public.scans WHERE user_id = %s AND scan_id NOT IN (
                SELECT scan_id FROM public.scans WHERE user_id = %s ORDER BY created_at DESC LIMIT %s
            )
            """,
            user_id, user_id, SCANS_KEPT,
        )
    return scan_id


def list_scans(user_id: str, limit: int = SCANS_KEPT, diagnosed_only: bool = False) -> List[Dict]:
    """This farmer's scans, newest first. diagnosed_only leaves out the refused photos."""
    where = "WHERE user_id = %s" + (" AND disease_id IS NOT NULL" if diagnosed_only else "")
    with database() as run:
        rows = run(
            f"SELECT {CHECKED} FROM public.scans {where} ORDER BY created_at DESC LIMIT %s",
            user_id, max(1, min(limit, SCANS_KEPT)),
        )
    return [_shape(r) for r in rows]


def get_scan(scan_id: str, user_id: str) -> Optional[Dict]:
    with database() as run:
        rows = run(f"SELECT {CHECKED} FROM public.scans WHERE scan_id = %s AND user_id = %s", scan_id, user_id)
    return _shape(rows[0]) if rows else None


def save_check(scan_id: str, user_id: str, field_id: Optional[str] = None, answers: Optional[Dict] = None,
               verdict: Optional[str] = None, conditions: Optional[Dict] = None) -> None:
    """Only what is given is changed. Conditions never replace the farm the farmer chose."""
    with database() as run:
        if conditions is not None:
            run("""UPDATE public.scans SET field_id = COALESCE(field_id, %s), conditions = %s
                   WHERE scan_id = %s AND user_id = %s AND (field_id IS NULL OR field_id = %s)""",
                field_id, json.dumps(conditions), scan_id, user_id, field_id)
            return
        run("""UPDATE public.scans SET conditions = CASE WHEN %s IS NULL OR field_id = %s THEN conditions END,
                      field_id = COALESCE(%s, field_id), answers = COALESCE(%s::jsonb, answers), verdict = COALESCE(%s, verdict)
               WHERE scan_id = %s AND user_id = %s""",
            field_id, field_id, field_id, None if answers is None else json.dumps(answers), verdict, scan_id, user_id)


def latest_scan(user_id: str) -> Optional[Dict]:
    """The most recent scan that actually produced a diagnosis, for "what did my last scan say"."""
    found = list_scans(user_id, limit=1, diagnosed_only=True)
    return found[0] if found else None


def set_expert_status(scan_id: str, status: str, note: Optional[str] = None) -> Optional[Dict]:
    """For an agriculture expert, who reviews other farmers' scans, so this is not owner-scoped.
    The route checks is_expert() before calling it."""
    with database() as run:
        rows = run(
            f"""
            UPDATE public.scans SET expert_status = %s,
                follow_up_note = COALESCE(%s, follow_up_note)
            WHERE scan_id = %s
            RETURNING {COLUMNS}
            """,
            status, note, scan_id,
        )
    return _shape(rows[0]) if rows else None


def mark_verified(scan_id: str, user_id: str, disease_id: str = "", note: str = "") -> Optional[Dict]:
    """The farmer confirming what their own scan turned out to be. Owner-scoped: this is the path
    the voice agent uses, and it must not be able to touch anyone else's scan."""
    with database() as run:
        rows = run(
            f"""
            UPDATE public.scans SET expert_status = 'Farmer confirmed',
                verified_disease_id = COALESCE(NULLIF(%s, ''), disease_id),
                follow_up_note = COALESCE(NULLIF(%s, ''), follow_up_note)
            WHERE scan_id = %s AND user_id = %s
            RETURNING {COLUMNS}
            """,
            disease_id, note, scan_id, user_id,
        )
    return _shape(rows[0]) if rows else None


def clear(user_id: str) -> int:
    """Deletes this farmer's scans. Only ever reached from the explicit button, never by the agent."""
    with database() as run:
        run("DELETE FROM public.scans WHERE user_id = %s", user_id)
        return run.changed


def refusal_rate(user_id: Optional[str] = None) -> Dict:
    """How many scans the capture gate turned away, and why. Used to tell whether it is set right."""
    where, values = ("WHERE user_id = %s", (user_id,)) if user_id else ("", ())
    with database() as run:
        rows = run(
            f"""SELECT COALESCE(block_reason, 'diagnosed') AS reason, COUNT(*) AS n
                FROM public.scans {where} GROUP BY 1 ORDER BY 2 DESC""",
            *values,
        )
    counts = {r["reason"]: int(r["n"]) for r in rows}
    total = sum(counts.values())
    refused = total - counts.get("diagnosed", 0)
    return {"total": total, "refused": refused,
            "refused_share": round(refused / total, 3) if total else None, "by_reason": counts}


def _shape(row: Dict) -> Dict:
    """Shapes a row the way ScanHistoryEntry expects, keeping the refusal fields alongside."""
    item = dict(row)
    item["timestamp"] = row["created_at"].isoformat() if row.get("created_at") else ""
    item["disease_id"] = row.get("disease_id") or ""
    item["disease_name"] = row.get("disease_name") or ""
    item["confidence"] = float(row["confidence"]) if row.get("confidence") is not None else 0.0
    item["quality_score"] = int(row["quality_score"]) if row.get("quality_score") is not None else 100
    item["top_candidates"] = row.get("top_candidates") or []
    item["answers"], item["verdict"] = row.get("answers") or {}, row.get("verdict") or ""
    return item
