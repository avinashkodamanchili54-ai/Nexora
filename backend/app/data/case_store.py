"""Farmer cases and everything that happened to them.

Kept in a file on this computer until CASES_DB_URL is "supabase" (the account database) or another Postgres address.
It is one or the other, never a silent fallback: that would leave half the cases in each place.
"""
import os
import re
import secrets
import sqlite3
import uuid
from contextlib import contextmanager
from datetime import datetime, timezone
from typing import Dict, List, Optional

from app.config import BASE_DIR, DATA_DIR
from app.data import user_store

DB_PATH = DATA_DIR / "cases.db"
SCHEMA = BASE_DIR / "db" / "001_cases.sql"
MAX_NEW_PER_DAY = 100
MAX_PER_CALLER = 3  # a day, so one prank caller cannot use up everyone's cases
WEB = "user:"  # a case sent from the app has this and the account id in place of the caller's number
MAX_UNKNOWN_CALLERS = 50  # a day, for all calls that came without a number

# What the case becomes after each event. None leaves it as it was.
STATUS_AFTER: Dict[str, Optional[str]] = {
    "reply": "answered", "visit": "answered", "undecided": "answered", "question": "needs_info",   # expert
    "farmer_answer": "open", "better": "closed", "same": "answered", "worse": "open", "heard": None,  # farmer
}
EXPERT_KINDS = ("reply", "visit", "undecided", "question")


class CaseError(Exception):
    pass


def same_phone(a: str, b: str) -> Optional[bool]:
    """None when either number is missing: the phone company may leave it out, and a case from the app has none."""
    if a.startswith(WEB) or b.startswith(WEB):
        return None
    return phone_digits(a) == phone_digits(b) if a and b else None


def phone_digits(phone: str) -> str:
    return re.sub(r"\D", "", phone or "")[-10:]


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


@contextmanager
def _database():
    """Gives run(sql, values) -> rows. Saves everything at the end, or nothing if something fails."""
    url = os.getenv("CASES_DB_URL", "").strip()
    pool = broken = None
    if url == "supabase":  # the connections the accounts use: opening a new one takes over a second
        pool, conn = user_store.borrow()
        mark = "%s"
    elif url:
        import psycopg2
        conn, mark = psycopg2.connect(url, connect_timeout=6), "%s"
    else:
        conn, mark = sqlite3.connect(DB_PATH, timeout=5), "?"
        conn.execute("PRAGMA foreign_keys = ON")
        conn.executescript(SCHEMA.read_text(encoding="utf-8"))

    def run(sql: str, *values) -> List[dict]:
        cursor = conn.cursor()
        cursor.execute(sql.replace("?", mark), values)
        run.changed = cursor.rowcount
        return [dict(zip([c[0] for c in cursor.description], row)) for row in cursor.fetchall()] if cursor.description else []

    try:
        yield run
        conn.commit()
    except BaseException:
        broken = bool(conn.closed) if pool else None
        if not broken:
            conn.rollback()
        raise
    finally:
        user_store.give_back(pool, conn, bool(broken)) if pool else conn.close()


def _event(run, number: str, actor: str, kind: str, text: str) -> None:
    run("INSERT INTO case_events (id, number, created_at, actor, kind, text) VALUES (?, ?, ?, ?, ?, ?)",
        uuid.uuid4().hex, number, _now(), actor, kind, text)


def create(*, language: str, crop: str, crop_age: str, symptoms: str, place: str = "", urgent: bool = False,
           caller: str = "", words: str = "", user_id: str = "") -> str:
    """Saves a new case and returns its number. The digits are 1 to 9, because 0 means help on a call."""
    with _database() as run:
        if run("SELECT COUNT(*) AS n FROM cases WHERE created_at >= ?", _now()[:10])[0]["n"] >= MAX_NEW_PER_DAY:
            raise CaseError("Too many cases today.")
        caller = WEB + user_id if user_id else phone_digits(caller)
        from_caller = run("SELECT COUNT(*) AS n FROM cases WHERE created_at >= ? AND caller = ?", _now()[:10], caller)[0]["n"]
        if from_caller >= (MAX_PER_CALLER if caller else MAX_UNKNOWN_CALLERS):
            raise CaseError("Too many cases from this caller today.")
        for _ in range(20):
            number = "".join(secrets.choice("123456789") for _ in range(6))
            if not run("SELECT number FROM cases WHERE number = ?", number):
                break
        else:
            raise CaseError("No free case number.")
        now = _now()
        run("INSERT INTO cases (number, created_at, updated_at, status, urgent, caller, language, crop, crop_age, symptoms, place) "
            "VALUES (?, ?, ?, 'open', ?, ?, ?, ?, ?, ?, ?)",
            number, now, now, int(urgent), caller, language, crop, crop_age, symptoms, place)
        _event(run, number, "farmer", "consent", "The farmer agreed to save this and share it with an expert.")
        if words:
            _event(run, number, "farmer", "words", words)
    return number


def get(number: str) -> Optional[dict]:
    with _database() as run:
        found = run("SELECT * FROM cases WHERE number = ?", number)
        if not found:
            return None
        events = run("SELECT created_at, actor, kind, text FROM case_events WHERE number = ? ORDER BY created_at", number)
    return {**found[0], "urgent": bool(found[0]["urgent"]), "events": events}


def waiting_first(limit: int = 200) -> List[dict]:
    """Cases for the expert's list: waiting ones first, urgent before the rest, oldest first."""
    with _database() as run:
        rows = run("SELECT number, created_at, updated_at, status, urgent, language, crop, crop_age, symptoms, place FROM cases "
                   "ORDER BY CASE status WHEN 'open' THEN 0 WHEN 'needs_info' THEN 1 WHEN 'answered' THEN 2 ELSE 3 END, "
                   "urgent DESC, created_at LIMIT ?", limit)
    return [{**r, "urgent": bool(r["urgent"])} for r in rows]


def sent_by(user_id: str) -> List[dict]:
    """The cases this account sent from the app, newest first. Phone cases are left out: an account's number is not
    checked, so showing them would let anyone read another farmer's cases by signing up with their number."""
    with _database() as run:
        rows = run("SELECT number, created_at, updated_at, status, urgent, language, crop, crop_age, symptoms, place FROM cases "
                   "WHERE caller = ? ORDER BY created_at DESC LIMIT 50", WEB + user_id)
    return [{**r, "urgent": bool(r["urgent"])} for r in rows]


def add_event(number: str, actor: str, kind: str, text: str = "") -> None:
    status = STATUS_AFTER[kind]
    with _database() as run:
        _event_status = "UPDATE cases SET updated_at = ?, status = COALESCE(?, status), urgent = CASE WHEN ? = 1 THEN 1 ELSE urgent END WHERE number = ?"
        if kind in EXPERT_KINDS:
            _event_status += " AND status <> 'closed'"
        run(_event_status, _now(), status, int(kind == "worse"), number)
        if run.changed != 1:
            raise CaseError("This case does not exist or is closed.")
        _event(run, number, actor, kind, text)
