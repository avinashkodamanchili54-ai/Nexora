import inspect
import os
import uuid

import pytest

from app.main import app
from app.data import case_store, store
from app.routers.auth import _get_current_user

from app.routers import predict
from app.services import call_tools, evidence_service, farm_context, web_agent_service as web_agent
from app.services.weather_service import weather_service


def _database_reachable() -> bool:
    try:
        return bool(store.healthy().get("ok"))
    except Exception:
        return False


DB_UP = _database_reachable()
needs_db = pytest.mark.skipif(not DB_UP, reason="no database reachable; set SUPABASE_DB_URL")


@pytest.fixture(autouse=True)
def _temporary_data(tmp_path, monkeypatch, request):
    """Keep test photos and cases out of the real app data."""
    monkeypatch.setattr(predict, "UPLOAD_DIR", tmp_path)
    monkeypatch.setattr(case_store, "DB_PATH", tmp_path / "cases.db")
    monkeypatch.delenv("CASES_DB_URL", raising=False)
    monkeypatch.setattr(evidence_service, "CLIMATE_FILE", tmp_path / "climate.json")
    monkeypatch.setattr(weather_service, "_kept", {})
    monkeypatch.setattr(web_agent, "CHATS_FILE", tmp_path / "chats.json")
    monkeypatch.setattr(weather_service, "_paused", {})
    if "farm_context" not in request.node.nodeid:   # no test may wait for a real farmer's weather
        monkeypatch.setattr(farm_context, "about", lambda *a, **k: farm_context.NOTHING)
    farm_context._kept.clear()
    # The audit is written by another thread, which may run after the rollback is over, so its rows reached the real table.
    if "audit" not in inspect.getsource(request.function):
        monkeypatch.setattr(web_agent, "_audit", lambda *a, **k: None)
    monkeypatch.setattr(call_tools, "warm_up", lambda: None)  # loading the real search model slows tests that measure time


@pytest.fixture(autouse=True)
def _rolled_back_database(monkeypatch):
    """Every database write a test makes is undone when the test ends.

    The app and the test run in one process, so pointing every store at a single connection for the
    duration of the test and rolling it back afterwards isolates the test completely. Nothing a
    test does can reach the real rows, and no test needs its own copy of the schema.

    The connection is opened on the first query, not for every test: most tests never touch the
    database, and a handshake to a database in another continent costs about a second each.

    One connection *per test* rather than one for the whole session, deliberately. A session-long
    transaction holds its locks until the end, and anything still talking to the real pool then
    waits on them forever - which is exactly what happened: the suite hung partway through
    test_private_data_and_advice.py. Per-test is a little slower and does not deadlock.

    Without a reachable database this does nothing and the tests that need one are skipped, so the
    suite still runs offline rather than failing in a way that looks like a broken app.
    """
    if not DB_UP:
        yield None
        return

    from contextlib import contextmanager

    import psycopg2
    from psycopg2.extras import RealDictCursor

    from app.config import SUPABASE_DB_URL

    held = {}

    def _connection():
        conn = held.get("conn")
        if conn is None:
            conn = held["conn"] = psycopg2.connect(SUPABASE_DB_URL, connect_timeout=10)
        return conn

    def _run(sql: str, *values):
        with _connection().cursor(cursor_factory=RealDictCursor) as cur:
            cur.execute(sql, values)
            _run.changed = cur.rowcount
            return [dict(r) for r in cur.fetchall()] if cur.description else []

    _run.changed = 0

    def _undo():
        if held.get("conn"):
            held["conn"].rollback()   # leave a clean session behind

    @contextmanager
    def one_connection():
        try:
            yield _run
        except BaseException:
            _undo()
            raise

    @contextmanager
    def one_cursor():
        """user_store talks in cursors rather than run(), so it needs its own shape of the hook.
        Without this, a test could register an account that the login in the same test cannot see,
        because the two would be on different connections."""
        try:
            with _connection().cursor(cursor_factory=RealDictCursor) as cur:
                yield cur
        except BaseException:
            _undo()
            raise

    monkeypatch.setattr(store, "database", one_connection)
    monkeypatch.setattr("app.data.user_store._cursor", one_cursor, raising=False)
    for module in ("field_store", "scan_store", "outbreak_store"):
        monkeypatch.setattr(f"app.data.{module}.database", one_connection, raising=False)
    try:
        yield _run
    finally:
        if held.get("conn"):
            held["conn"].rollback()   # nothing the test wrote is kept
            held["conn"].close()


@pytest.fixture
def db_user(_rolled_back_database):
    """Creates a throwaway account the test's own rows can hang off, and rolls it back after.

    Fields and scans reference users(user_id), so a test that writes either needs an owner. This one
    exists only inside the test's transaction and is never committed.
    """
    if not DB_UP:
        pytest.skip("no database reachable")
    run = _rolled_back_database

    def make(user_id="farmer-1", phone="9000000001", name="Test"):
        run(
            """INSERT INTO public.users (user_id, phone, name, password_hash, created_at)
               VALUES (%s, %s, %s, 'x', 0) ON CONFLICT (user_id) DO NOTHING""",
            user_id, phone, name,
        )
        return {"user_id": user_id, "phone": phone, "name": name}

    return make


@pytest.fixture
def signed_in(_rolled_back_database):
    """Sign in as a test farmer. Call it with another id to switch farmer.

    The account row is created as well, inside the test's rolled-back transaction, because fields
    and scans reference users(user_id): without it a test that saves a scan fails on the foreign
    key rather than on what it was actually checking.
    """
    run = _rolled_back_database

    def as_user(user_id="farmer-1", phone="9000000001"):
        if run is not None:
            run(
                """INSERT INTO public.users (user_id, phone, name, password_hash, created_at)
                   VALUES (%s, %s, 'Test', 'x', 0) ON CONFLICT (user_id) DO NOTHING""",
                user_id, phone,
            )
        app.dependency_overrides[_get_current_user] = lambda: {"user_id": user_id, "phone": phone, "name": "Test"}
    as_user()
    yield as_user
    app.dependency_overrides.pop(_get_current_user, None)
