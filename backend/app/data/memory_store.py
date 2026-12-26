"""The farm's long record: what was found, what was advised, what was seen.

The chat session lasts thirty minutes and lives in a JSON file. That is enough to finish one
conversation and nothing more. A farmer who asks on Friday about Tuesday's diagnosis was starting
from nothing, and the agent had no way to notice it was about to contradict itself.

Rows here are written by the code that produced the fact - the scan, the register lookup, the
satellite job - and never by the model. The agent may read them back and must not add to them,
so it can only remember things that actually happened.
"""
import uuid
from typing import Dict, List, Optional

import psycopg2

from app.data import store

# Only facts the code concluded. What the agent said lives in chat_turns instead: a transcript
# is a record of a conversation, while a note is evidence, and the two must not be confused.
KINDS = ("disease", "medicine", "monitoring")
KEEP_DAYS = 400   # a little over one crop year, so last season can still be compared


def _run(work):
    try:
        with store.database() as run:
            return work(run)
    except psycopg2.Error as exc:   # 016_farm_memory.sql may not have been run yet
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


def remember(user_id: str, kind: str, subject: str, detail: str,
             field_id: Optional[str] = None, scan_id: Optional[str] = None,
             source: str = "") -> None:
    """Keep one fact. Never raises: losing a note must not cost the farmer their answer."""
    if kind not in KINDS or not user_id or not (subject or detail):
        return
    _optional_write(
        """INSERT INTO public.farm_notes (user_id, kind, subject, detail, field_id, scan_id, source)
           VALUES (%s, %s, %s, %s, %s, %s, %s)""",
        user_id, kind, subject[:200], detail[:1000], field_id, scan_id, source[:60])


def recall(user_id: str, kind: str = "", limit: int = 5) -> List[Dict]:
    """The most recent facts, newest first. One kind, or all of them."""
    if kind and kind not in KINDS:
        return []
    limit = max(1, min(int(limit or 5), 20))
    if kind:
        return _run(lambda run: run(
            """SELECT kind, subject, detail, field_id, created_at FROM public.farm_notes
               WHERE user_id = %s AND kind = %s AND created_at > now() - make_interval(days => %s)
               ORDER BY created_at DESC LIMIT %s""", user_id, kind, KEEP_DAYS, limit))
    return _run(lambda run: run(
        """SELECT kind, subject, detail, field_id, created_at FROM public.farm_notes
           WHERE user_id = %s AND created_at > now() - make_interval(days => %s)
           ORDER BY created_at DESC LIMIT %s""", user_id, KEEP_DAYS, limit))
