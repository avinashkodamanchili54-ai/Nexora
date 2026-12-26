"""The transcript: what the farmer asked and what the agent answered.

Separate from farm_notes on purpose. A note is evidence the code concluded; a turn is something
somebody said, model text included. Keeping them in one table would let a sentence the model
produced be read back later as a fact.

Writes never raise. Losing a transcript line must not cost the farmer their answer.
"""
from typing import Dict, List

import psycopg2

from app.data import store

KEEP_DAYS = 400


def _run(work):
    try:
        with store.database() as run:
            return work(run)
    except psycopg2.Error as exc:   # 017_chat_turns.sql may not have been run yet
        raise store.DatabaseUnavailable(type(exc).__name__) from exc



_given_up = False     # set once the table is found to be missing, so we stop trying every turn


def _optional_write(sql: str, *values) -> None:
    """A write the farmer's answer does not depend on.

    Two things must never happen: an exception reaching the caller, and - less obvious but worse -
    a failed statement aborting the caller's transaction, which would make every later query in
    that request fail too. So it runs inside a savepoint, and if the table is not there (the
    migration has not been run) it gives up for the life of the process rather than poisoning a
    transaction once a turn.
    """
    global _given_up
    if _given_up:
        return
    try:
        with store.database() as run:
            run("SAVEPOINT optional_write")
            try:
                run(sql, *values)
                run("RELEASE SAVEPOINT optional_write")
            except psycopg2.Error:
                run("ROLLBACK TO SAVEPOINT optional_write")
                _given_up = True
    except Exception:   # noqa: BLE001 - nothing here is worth an exception
        _given_up = True


def save_turn(user_id: str, session_id: str, role: str, text: str, channel: str = "web") -> None:
    if role not in ("user", "assistant") or not (user_id and text):
        return
    _optional_write(
        """INSERT INTO public.chat_turns (user_id, session_id, channel, role, text)
           VALUES (%s, %s, %s, %s, %s)""",
        user_id, session_id or "", channel if channel in ("web", "phone") else "web",
        role, text[:4000])


def recent(user_id: str, limit: int = 20) -> List[Dict]:
    """The farmer's last turns, oldest first, so they read as a conversation."""
    limit = max(1, min(int(limit or 20), 100))
    rows = _run(lambda run: run(
        """SELECT role, text, channel, created_at FROM public.chat_turns
           WHERE user_id = %s AND created_at > now() - make_interval(days => %s)
           ORDER BY created_at DESC, id DESC LIMIT %s""", user_id, KEEP_DAYS, limit))
    return list(reversed(rows or []))
