"""The last weather of each saved field, and every alert each farmer was given, read or not."""

import json
from datetime import datetime
from typing import Dict, List, Set, Tuple

import psycopg2

from app.data import store

KEPT_DAYS = 90  # after it stopped being shown


def _run(work):
    try:
        with store.database() as run:
            return work(run)
    except psycopg2.Error as exc:   # for example, 012_farm_alerts.sql has not been run yet
        raise store.DatabaseUnavailable(type(exc).__name__) from exc


def weather_of(field_ids: List[str]) -> Dict[str, Dict]:
    rows = _run(lambda run: run(
        "SELECT field_id, place, fetched_at, report FROM public.field_weather WHERE field_id = ANY(%s)", field_ids))
    return {r["field_id"]: r for r in rows}


def save_weather(rows: List[Tuple[str, str, datetime, Dict]]) -> None:
    def work(run):
        for field_id, place, fetched_at, report in rows:
            # From the fields table, so a field deleted meanwhile does not stop the others.
            run("""INSERT INTO public.field_weather (field_id, place, fetched_at, report)
                   SELECT field_id, %s, %s, %s FROM public.fields WHERE field_id = %s
                   ON CONFLICT (field_id) DO UPDATE SET place = EXCLUDED.place,
                       fetched_at = EXCLUDED.fetched_at, report = EXCLUDED.report""",
                place, fetched_at, json.dumps(report), field_id)
    _run(work)


def save(user_id: str, alerts: List[Dict]) -> Dict[str, Dict]:
    """Keeps these alerts, one row each. Returns, by id, whether each was read and when it was first given.
    An alert that is already there keeps both; only its measured values are renewed."""
    rows = [{"alert_id": a["id"], "field_id": a.get("farm_id"), "kind": a["type"], "severity": a["severity"],
             "show_until": a["show_until"], "content": a} for a in {a["id"]: a for a in alerts}.values()]
    saved = _run(lambda run: run(
        """INSERT INTO public.farm_alerts (user_id, alert_id, field_id, kind, severity, content, show_until)
           SELECT %s, r.alert_id, r.field_id, r.kind, r.severity, r.content, r.show_until
           FROM jsonb_to_recordset(%s::jsonb) AS r (alert_id text, field_id text, kind text, severity text, content jsonb, show_until timestamptz)
           ON CONFLICT (user_id, alert_id) DO UPDATE SET content = EXCLUDED.content, severity = EXCLUDED.severity, show_until = EXCLUDED.show_until
           RETURNING alert_id, is_read, created_at""", user_id, json.dumps(rows))) if rows else []
    return {r["alert_id"]: r for r in saved}


def unread_photos(user_id: str) -> List[Dict]:
    """Photo results the farmer has not read yet. A newer photo of another leaf does not hide them."""
    return [r["content"] for r in _run(lambda run: run(
        """SELECT content FROM public.farm_alerts WHERE user_id = %s AND kind = 'photo' AND NOT is_read AND show_until > now()
           ORDER BY created_at DESC LIMIT 5""", user_id))]


def to_tell(phone: str, most: int) -> List[Dict]:
    """For a farmer who rings us: alerts neither read nor heard yet, the most serious first."""
    return _run(lambda run: run(
        """SELECT a.user_id, a.alert_id, a.content FROM public.farm_alerts a JOIN public.users u USING (user_id)
           WHERE u.phone = %s AND NOT a.is_read AND a.told_at IS NULL AND a.show_until > now()
           ORDER BY array_position(ARRAY['critical', 'high', 'moderate'], a.severity), a.created_at DESC LIMIT %s""", phone, most))


def told(user_id: str, alert_ids: List[str]) -> None:
    _run(lambda run: run("UPDATE public.farm_alerts SET told_at = now() WHERE user_id = %s AND alert_id = ANY(%s)", user_id, alert_ids))


def told_ids(user_id: str) -> Set[str]:
    return {r["alert_id"] for r in _run(lambda run: run(
        "SELECT alert_id FROM public.farm_alerts WHERE user_id = %s AND told_at IS NOT NULL", user_id))}


def mark_read(user_id: str, alert_ids: List[str]) -> int:
    def work(run):
        changed = run("""UPDATE public.farm_alerts SET is_read = true, read_at = now()
                         WHERE user_id = %s AND alert_id = ANY(%s) AND NOT is_read RETURNING alert_id""", user_id, alert_ids)
        run("DELETE FROM public.farm_alerts WHERE user_id = %s AND show_until < now() - make_interval(days => %s)", user_id, KEPT_DAYS)
        return len(changed)
    return _run(work)
