"""Saved satellite results, one current result for each field and one row for each image."""

import json
from datetime import date
from typing import Dict, Optional

import psycopg2

from app.data import store


def _run(work):
    try:
        with store.database() as run:
            return work(run)
    except psycopg2.Error as exc:   # for example, 009_field_checks.sql has not been run yet
        raise store.DatabaseUnavailable(type(exc).__name__) from exc


def latest(field_id: str, place: str) -> Optional[Dict]:
    """The saved check of this field, only if it was made for the same outline or point."""
    rows = _run(lambda run: run(
        "SELECT checked_on, newest_image, result FROM public.field_checks WHERE field_id = %s AND place = %s",
        field_id, place))
    return rows[0] if rows else None


def save(field_id: str, place: str, result: Dict, newest_image: Optional[date]) -> None:
    def work(run):
        run("""INSERT INTO public.field_checks (field_id, place, checked_on, newest_image, result)
               VALUES (%s, %s, %s, %s, %s)
               ON CONFLICT (field_id) DO UPDATE SET place = EXCLUDED.place, checked_on = EXCLUDED.checked_on,
                   newest_image = EXCLUDED.newest_image, result = EXCLUDED.result""",
            field_id, place, date.today(), newest_image, json.dumps(result))
        for r in result["readings"]:
            run("""INSERT INTO public.field_readings (field_id, place, image_date, ndvi, ndmi, clear_percent, source)
                   VALUES (%s, %s, %s, %s, %s, %s, %s)
                   ON CONFLICT (field_id, place, image_date) DO UPDATE SET ndvi = EXCLUDED.ndvi, ndmi = EXCLUDED.ndmi,
                       clear_percent = EXCLUDED.clear_percent, source = EXCLUDED.source""",
                field_id, place, r["date"], r["ndvi"], r["ndmi"], r["clear_percent"], result.get("source") or "")
    _run(work)


def checked_today(field_id: str) -> None:
    """Checked, and there was no new image."""
    _run(lambda run: run("UPDATE public.field_checks SET checked_on = %s WHERE field_id = %s", date.today(), field_id))
