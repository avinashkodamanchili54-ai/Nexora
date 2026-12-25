"""Who agreed to alert calls, and which calls were made."""

from datetime import date
from typing import Dict, List, Optional, Set

import psycopg2

from app.data import store

TRIES = 2  # an alert nobody answered is called about on two days at most. A call the phone company refused never rang


def _run(work):
    try:
        with store.database() as run:
            return work(run)
    except psycopg2.Error as exc:   # for example, 011_alert_calls.sql has not been run yet
        raise store.DatabaseUnavailable(type(exc).__name__) from exc


def agreed(user_id: str) -> bool:
    return bool(_run(lambda run: run("SELECT 1 FROM public.alert_call_consent WHERE user_id = %s", user_id)))


def set_agreed(user_id: str, on: bool) -> None:
    sql = ("INSERT INTO public.alert_call_consent (user_id) VALUES (%s) ON CONFLICT DO NOTHING" if on
           else "DELETE FROM public.alert_call_consent WHERE user_id = %s")
    _run(lambda run: run(sql, user_id))


def farmers_to_check(day: date) -> List[Dict]:
    """Farmers who agreed and were not called today."""
    return _run(lambda run: run(
        """SELECT u.user_id, u.phone, u.preferred_language FROM public.alert_call_consent c
           JOIN public.users u USING (user_id)
           WHERE NOT EXISTS (SELECT 1 FROM public.alert_calls a WHERE a.user_id = u.user_id AND a.day = %s)
           ORDER BY c.agreed_at""", day))


def calls_on(day: date) -> int:
    return _run(lambda run: run("SELECT count(*) AS n FROM public.alert_calls WHERE day = %s", day))[0]["n"]


def already_told(user_id: str) -> Set[str]:
    rows = _run(lambda run: run(
        """SELECT alert_id FROM public.alert_calls, unnest(alert_ids) AS alert_id WHERE user_id = %s
           GROUP BY alert_id HAVING bool_or(status = 'answered') OR count(*) FILTER (WHERE status <> 'failed') >= %s""", user_id, TRIES))
    return {r["alert_id"] for r in rows}


def claim(call_id: str, user_id: str, day: date, alert_ids: List[str], language: str, words: str) -> bool:
    """Saved before the phone company is asked, so the same farmer can never be called twice in a day."""
    return bool(_run(lambda run: run(
        """INSERT INTO public.alert_calls (call_id, user_id, day, alert_ids, language, words, status)
           VALUES (%s, %s, %s, %s, %s, %s, 'starting') ON CONFLICT (user_id, day) DO NOTHING RETURNING call_id""",
        call_id, user_id, day, alert_ids, language, words)))


def placed(call_id: str, status: str, call_sid: Optional[str] = None) -> None:
    # An answered call stays answered, even when Exotel's reply to our request comes late.
    _run(lambda run: run(
        """UPDATE public.alert_calls SET call_sid = COALESCE(%s, call_sid),
           status = CASE WHEN status = 'answered' THEN status ELSE %s END WHERE call_id = %s""", call_sid, status, call_id))


def answered(call_sid: str) -> Optional[Dict]:
    """The alert call with this Exotel id, now marked as answered. None for a farmer who dialled us."""
    rows = _run(lambda run: run(
        """UPDATE public.alert_calls a SET status = 'answered' FROM public.users u
           WHERE a.call_sid = %s AND u.user_id = a.user_id AND a.created_at > now() - interval '10 minutes'
           RETURNING a.user_id, a.language, a.words, u.phone""", call_sid))
    return rows[0] if rows else None
