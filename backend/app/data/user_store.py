"""
User store: Supabase PostgreSQL database.
Uses only the server's own database login. The publishable key was public, so nothing may depend on it.
Supports phone and email lookup.
"""
import json
import re
import time
import uuid
from contextlib import contextmanager
from typing import Optional

import psycopg2
from psycopg2.pool import PoolError, ThreadedConnectionPool
from psycopg2.extras import RealDictCursor

from app.config import SUPABASE_DB_URL

_pool: Optional[ThreadedConnectionPool] = None
_last_used: dict = {}  # connection -> when it was given back
IDLE_SECONDS = 20


WAIT_SECONDS = 5


def _get_pool() -> ThreadedConnectionPool:
    global _pool
    if _pool is None or _pool.closed:
        _pool = ThreadedConnectionPool(
            minconn=1,
            maxconn=10,
            dsn=SUPABASE_DB_URL,
            connect_timeout=6,
            keepalives_idle=30,
            tcp_user_timeout=10000,
        )
    return _pool


class DatabaseUnavailable(Exception):
    """The database cannot be reached. This is not the same as a wrong password."""


def get_pool() -> ThreadedConnectionPool:
    """The one connection pool for this process. app.data.store shares it, so the whole app
    opens a single set of connections to Supabase rather than one set per store."""
    return _get_pool()


def take(pool):
    """A connection, waiting a few seconds for a free one. Opening a page asks for more at once than the pool holds,
    and giving up at once showed the farmer "records cannot be reached"."""
    until = time.monotonic() + WAIT_SECONDS
    while True:
        try:
            return pool.getconn()
        except PoolError:
            if pool.closed or time.monotonic() >= until:
                raise
            time.sleep(0.05)


def borrow():
    """(pool, a connection that works). One left unused for a while may have been closed by the database or the
    network, so it is checked first and replaced. Without this the first request after a quiet spell fails."""
    pool = _get_pool()
    conn = take(pool)
    now = time.monotonic()
    if now - _last_used.pop(id(conn), now) > IDLE_SECONDS and conn.info.transaction_status == 0:
        try:
            with conn.cursor() as cur:
                cur.execute("SELECT 1")
            conn.rollback()
        except psycopg2.Error:
            pool.putconn(conn, close=True)
            conn = take(pool)
    return pool, conn


def give_back(pool, conn, broken: bool = False) -> None:
    if not broken:
        _last_used[id(conn)] = time.monotonic()
    pool.putconn(conn, close=broken)


@contextmanager
def _cursor():
    try:
        pool, conn = borrow()
    except psycopg2.Error as exc:
        raise DatabaseUnavailable(type(exc).__name__) from exc
    broken = False
    try:
        with conn.cursor(cursor_factory=RealDictCursor) as cur:
            yield cur
        conn.commit()
    except (psycopg2.OperationalError, psycopg2.InterfaceError) as exc:
        broken = True  # an old connection the database has closed
        raise DatabaseUnavailable(type(exc).__name__) from exc
    except BaseException:
        conn.rollback()
        raise
    finally:
        give_back(pool, conn, broken)


def _format_row(row: dict) -> dict:
    if not row:
        return {}
    item = dict(row)
    if isinstance(item.get("farm_profile"), str):
        try:
            item["farm_profile"] = json.loads(item["farm_profile"])
        except Exception:
            item["farm_profile"] = {}
    elif item.get("farm_profile") is None:
        item["farm_profile"] = {}
    return item


def get_user(identifier: str) -> Optional[dict]:
    identifier = identifier.strip().lower()
    digits = "" if "@" in identifier else re.sub(r"\D", "", identifier)[-10:]
    with _cursor() as cur:
        # Older accounts may have +91 or 0 in front of the number. An exact match wins.
        cur.execute(
            r"""
            SELECT phone, email, user_id, name, password_hash, preferred_language, crop_type, crop_mode, farm_profile, created_at
            FROM public.users
            WHERE LOWER(phone) = %s OR LOWER(COALESCE(email, '')) = %s
                OR (LENGTH(%s) = 10 AND RIGHT(REGEXP_REPLACE(phone, '\D', '', 'g'), 10) = %s)
            ORDER BY (LOWER(phone) = %s) DESC, created_at
            LIMIT 1;
            """,
            (identifier, identifier, digits, digits, identifier),
        )
        row = cur.fetchone()
    return _format_row(dict(row)) if row else None


def create_user(
    phone: str,
    name: str,
    password_hash: str,
    preferred_language: str,
    crop_type: str,
    crop_mode: str,
    email: Optional[str] = None,
) -> dict:
    clean_phone = phone.strip()
    clean_email = email.strip().lower() if email else None
    user = {
        "phone": clean_phone,
        "email": clean_email,
        "user_id": str(uuid.uuid4()),
        "name": name.strip(),
        "password_hash": password_hash,
        "preferred_language": preferred_language,
        "crop_type": crop_type,
        "crop_mode": crop_mode,
        "farm_profile": {},
        "created_at": int(time.time()),
    }

    columns = list(user)
    with _cursor() as cur:
        cur.execute(
            f"INSERT INTO public.users ({', '.join(columns)}) VALUES ({', '.join(['%s'] * len(columns))});",
            [json.dumps(user[c]) if c == "farm_profile" else user[c] for c in columns],
        )
    return user


def update_user(identifier: str, updates: dict) -> Optional[dict]:
    identifier = identifier.strip().lower()
    if not updates:
        return get_user(identifier)

    allowed_keys = {
        "name",
        "email",
        "preferred_language",
        "crop_type",
        "crop_mode",
        "farm_profile",
    }
    filtered = {k: v for k, v in updates.items() if k in allowed_keys}
    if "email" in filtered and filtered["email"]:
        filtered["email"] = filtered["email"].strip().lower()
    if not filtered:
        return get_user(identifier)

    names = list(filtered)  # only names from allowed_keys reach the SQL
    values = [json.dumps(filtered[n]) if isinstance(filtered[n], dict) else filtered[n] for n in names]
    with _cursor() as cur:
        cur.execute(
            f"""
            UPDATE public.users SET {', '.join(f'{n} = %s' for n in names)}
            WHERE LOWER(phone) = %s OR LOWER(COALESCE(email, '')) = %s
            RETURNING phone, email, user_id, name, password_hash, preferred_language, crop_type, crop_mode, farm_profile, created_at;
            """,
            [*values, identifier, identifier],
        )
        row = cur.fetchone()
    return _format_row(dict(row)) if row else None


def phone_exists(phone: str) -> bool:
    return get_user(phone) is not None


def email_exists(email: str) -> bool:
    if not email:
        return False
    return get_user(email) is not None
