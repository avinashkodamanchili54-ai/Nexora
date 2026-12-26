"""One database for the whole app.

Everything that used to live in a JSON file next to the code now lives here, in the same Postgres
database as the accounts. The point is that two copies of the same fact cannot disagree: scan
history used to exist both in local_data/scan_history.json and in the browser's localStorage, and
nothing kept them in step.

There is deliberately no fallback to a local file. If the database is unreachable the app says so,
once, and stops; a silent fallback would leave half the farmer's records in each place, which is
worse than an outage because nobody notices until the data is needed.
"""

import logging
from contextlib import contextmanager
from typing import Callable, Dict, List

import psycopg2
from psycopg2.extras import RealDictCursor

from app.config import BASE_DIR
from app.data.user_store import DatabaseUnavailable, get_pool, take

log = logging.getLogger("store")

# Applied in order. Each one is written so that running it twice changes nothing.
MIGRATIONS = (
    "000_accounts.sql",
    "001_cases.sql",
    "003_fields.sql",
    "004_scans.sql",
    "005_outbreaks.sql",
    "006_agent_actions.sql",
    "008_land_record.sql",
    "009_field_checks.sql",
    "010_alerts.sql",
    "011_alert_calls.sql",
    "012_farm_alerts.sql",
    "013_one_check.sql",
    "014_spray_diary.sql",
    "015_waste_market.sql",
    "016_farm_memory.sql",
    "017_chat_turns.sql",
)
SECURITY = ("002_supabase_security.sql", "007_security.sql")

Run = Callable[..., List[Dict]]


@contextmanager
def database():
    """Yields run(sql, *values) -> rows. Commits at the end, or rolls back if anything fails.

    Same shape as case_store._database so the two read alike, but on the shared pool.
    """
    try:
        pool = get_pool()
        conn = take(pool)
    except psycopg2.Error as exc:
        raise DatabaseUnavailable(type(exc).__name__) from exc

    broken = False

    def run(sql: str, *values) -> List[Dict]:
        with conn.cursor(cursor_factory=RealDictCursor) as cur:
            cur.execute(sql, values)
            run.changed = cur.rowcount
            return [dict(row) for row in cur.fetchall()] if cur.description else []

    run.changed = 0
    try:
        yield run
        conn.commit()
    except (psycopg2.OperationalError, psycopg2.InterfaceError) as exc:
        broken = True  # a connection the database has since closed
        raise DatabaseUnavailable(type(exc).__name__) from exc
    except BaseException:
        conn.rollback()
        raise
    finally:
        pool.putconn(conn, close=broken)


def migrate(include_security: bool = True) -> List[str]:
    """Creates any table that is missing. Safe to run on every start and on a database that is
    already full: every statement in the migrations is IF NOT EXISTS or an idempotent ALTER."""
    applied = []
    folder = BASE_DIR / "db"
    for name in MIGRATIONS + (SECURITY if include_security else ()):
        path = folder / name
        if not path.exists():
            continue
        with database() as run:
            run(path.read_text(encoding="utf-8"))
        applied.append(name)
    return applied


def healthy() -> Dict:
    """For /api/health/db. Never raises: the health check must answer even when the answer is no."""
    try:
        with database() as run:
            rows = run("SELECT 1 AS ok")
        return {"database": "up", "ok": bool(rows)}
    except DatabaseUnavailable as exc:
        return {"database": "down", "ok": False, "reason": type(exc).__name__}
    except psycopg2.Error as exc:
        return {"database": "down", "ok": False, "reason": type(exc).__name__}


__all__ = ["database", "migrate", "healthy", "DatabaseUnavailable"]
