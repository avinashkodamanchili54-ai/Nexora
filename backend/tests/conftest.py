import pytest

from app.main import app
from app.data import case_store
from app.routers.auth import _get_current_user

from app.routers import farmers, history, predict, weather
from app.services import call_tools


@pytest.fixture(autouse=True)
def _temporary_data(tmp_path, monkeypatch):
    """Keep test reports, scans and photos out of the real app data."""
    monkeypatch.setattr(weather, "OUTBREAKS_FILE", tmp_path / "outbreaks.json")
    monkeypatch.setattr(farmers, "FARMERS_FILE", tmp_path / "farmers.json")
    monkeypatch.setattr(predict, "HISTORY_FILE", tmp_path / "scan_history.json")
    monkeypatch.setattr(history, "HISTORY_FILE", tmp_path / "scan_history.json")
    monkeypatch.setattr(predict, "UPLOAD_DIR", tmp_path)
    monkeypatch.setattr(case_store, "DB_PATH", tmp_path / "cases.db")
    monkeypatch.delenv("CASES_DB_URL", raising=False)
    monkeypatch.setattr(call_tools, "warm_up", lambda: None)  # loading the real search model slows tests that measure time


@pytest.fixture
def signed_in():
    """Sign in as a test farmer without the real user database. Call it with another id to switch farmer."""
    def as_user(user_id="farmer-1", phone="9000000001"):
        app.dependency_overrides[_get_current_user] = lambda: {"user_id": user_id, "phone": phone, "name": "Test"}
    as_user()
    yield as_user
    app.dependency_overrides.pop(_get_current_user, None)
