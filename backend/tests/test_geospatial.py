"""The satellite reader must calculate correctly and never invent a reading."""

from datetime import date, timedelta

from fastapi.testclient import TestClient
import numpy as np
import pytest

rasterio = pytest.importorskip("rasterio")
from rasterio.transform import from_origin  # noqa: E402
from rasterio.warp import transform  # noqa: E402

from app.main import app  # noqa: E402
from app.routers.auth import _get_current_user  # noqa: E402
from app.services import geospatial_service as geo  # noqa: E402
from app.services.geospatial_service import GeospatialService, Scene, area_acres, summarise_trend  # noqa: E402

LAT, LON = 18.60, 84.23  # near Tekkali, Andhra Pradesh
CRS = "EPSG:32645"
TODAY = date.today()


def square(half_m, lat=LAT, lon=LON):
    dy = half_m / 111320
    dx = dy / np.cos(np.radians(lat))
    return [(lon - dx, lat - dy), (lon + dx, lat - dy), (lon + dx, lat + dy), (lon - dx, lat + dy)]


def make_scene(folder, day, tile="A", red=1000, nir=5000, swir=3000, cloud=0.0, offset=0, blue=None):
    """A 4 km fake image. `cloud` is the share of rows, from the top of the field box, that are cloudy."""
    (x,), (y,) = transform("EPSG:4326", CRS, [LON], [LAT])
    west, north = round(x / 20) * 20 - 2000, round(y / 20) * 20 + 2000
    scl = np.full((200, 200), 4, "uint8")
    if cloud:
        scl[: 95 + int(10 * cloud)] = 9
    bands = {}
    for name, size, data in (("blue", 10, red // 2 - offset // 2 if blue is None else blue), ("red", 10, red), ("nir", 10, nir), ("swir", 20, swir), ("scl", 20, scl)):
        n = 4000 // size
        path = folder / f"{day}_{tile}_{name}.tif"
        values = data if isinstance(data, np.ndarray) else np.full((n, n), data, "uint16")
        with rasterio.open(path, "w", driver="GTiff", width=n, height=n, count=1, dtype=values.dtype,
                           crs=CRS, transform=from_origin(west, north, size, size)) as dst:
            dst.write(values, 1)
        bands[name] = str(path)
    return Scene(day, tile, bands, offset)


def service(monkeypatch, scenes=None, backup=None):
    s = GeospatialService()

    def give(value):
        def search(*_):
            if value is None:
                raise OSError("offline")
            return value
        return search

    monkeypatch.setattr(s, "_earth_search", give(scenes))
    monkeypatch.setattr(s, "_planetary", give(backup))
    return s


def ago(days):
    return (TODAY - timedelta(days=days)).isoformat()


def test_values_and_details_are_correct(tmp_path, monkeypatch):
    result = service(monkeypatch, [make_scene(tmp_path, ago(3))]).field_health(boundary=square(50))
    assert result["available"] and result["view"] == "field"
    assert result["latest"]["ndvi"] == pytest.approx(4000 / 6000, abs=0.001)
    assert result["latest"]["ndmi"] == pytest.approx(2000 / 8000, abs=0.001)
    assert result["latest"]["clear_percent"] == 100 and result["latest"]["days_old"] == 3
    assert result["acres"] == pytest.approx(2.47, abs=0.03)
    assert 55 <= result["latest"]["pixels"] <= 81  # 100 squares of 10 m, minus the edge
    assert result["trend"] == "unknown"  # one image is never a trend


def test_backup_source_offset_gives_the_same_answer(tmp_path, monkeypatch):
    main = service(monkeypatch, [make_scene(tmp_path, ago(3))]).field_health(boundary=square(50))
    raw = make_scene(tmp_path, ago(3), "B", red=2000, nir=6000, swir=4000, offset=-1000)
    backup = service(monkeypatch, None, [raw]).field_health(boundary=square(50))
    assert backup["latest"]["ndvi"] == main["latest"]["ndvi"] and "Planetary" in backup["source"]


def test_cloud_is_not_reported_as_a_reading(tmp_path, monkeypatch):
    result = service(monkeypatch, [make_scene(tmp_path, ago(3), cloud=1.0)]).field_health(boundary=square(50))
    assert (result["available"], result["reason"]) == (False, "no_clear_view")
    assert result["latest"] is None and result["readings"] == []


def test_thin_haze_missed_by_the_cloud_mask_is_not_a_reading(tmp_path, monkeypatch):
    hazy = make_scene(tmp_path, ago(3), red=2000, nir=4000, blue=1900)
    assert service(monkeypatch, [hazy]).field_health(boundary=square(50))["reason"] == "no_clear_view"
    bright_soil = make_scene(tmp_path, ago(4), red=2600, nir=3200, blue=1500)  # as much blue, but far more red
    assert service(monkeypatch, [bright_soil]).field_health(boundary=square(50))["available"]


def test_offline_and_broken_images_are_not_called_cloud(tmp_path, monkeypatch):
    assert service(monkeypatch).field_health(boundary=square(50))["reason"] == "satellite_unavailable"
    broken = Scene(ago(2), "A", dict.fromkeys(("red", "nir", "blue", "swir", "scl"), str(tmp_path / "missing.tif")), 0)
    assert service(monkeypatch, [broken]).field_health(boundary=square(50))["reason"] == "satellite_unavailable"


def test_same_day_from_two_tiles_counts_once(tmp_path, monkeypatch):
    scenes = [make_scene(tmp_path, ago(3), "A"), make_scene(tmp_path, ago(3), "B")]
    result = service(monkeypatch, scenes).field_health(LAT, LON)
    assert result["images_checked"] == 1 and len(result["readings"]) == 1 and result["view"] == "area"


@pytest.mark.parametrize("ring, reason", [
    (square(20), "too_small"),
    (square(600), "too_large"),
    (square(50)[:2], "bad_outline"),
    ([square(50)[i] for i in (0, 2, 1, 3)], "bad_outline"),
    (square(50, lat=51.5, lon=0.1), "outside_india"),
])
def test_bad_outlines_are_refused_before_any_download(monkeypatch, ring, reason):
    result = service(monkeypatch).field_health(boundary=ring)
    assert (result["available"], result["reason"]) == (False, reason) and result["message"]


def test_trend_needs_enough_recent_images():
    def rows(values, last=5):
        n = len(values)
        return [{"date": ago(last + 10 * (n - 1 - i)), "ndvi": v} for i, v in enumerate(values)]

    assert summarise_trend(rows([0.3, 0.3, 0.45, 0.6, 0.6])) == "rising"
    assert summarise_trend(rows([0.7, 0.7, 0.55, 0.4, 0.4])) == "falling"
    assert summarise_trend(rows([0.5, 0.5, 0.52, 0.55, 0.52])) == "steady"
    assert summarise_trend(rows([0.3, 0.6, 0.7])) == "unknown"
    assert summarise_trend(rows([0.6, 0.6, 0.6, 0.6, 0.45])) == "steady"  # one low image does not make a fall
    assert summarise_trend(rows([0.50, 0.44, 0.38, 0.33, 0.28])) == "falling"  # a slow fall is still a fall
    assert summarise_trend([]) == "unknown"
    assert summarise_trend(rows([0.3, 0.3, 0.45, 0.6, 0.6], last=45)) == "unknown"


def test_area_matches_a_known_square():
    assert area_acres(square(100)) == pytest.approx(40000 / geo.ACRE_M2, rel=0.01)


def test_endpoint_needs_login(monkeypatch):
    client = TestClient(app)
    body = {"lat": LAT, "lon": LON}
    assert client.post("/api/geo/field-health", json=body).status_code == 401
    app.dependency_overrides[_get_current_user] = lambda: {"user_id": "t"}
    try:
        monkeypatch.setattr(geo.geospatial_service, "field_health", lambda *a: {"available": False, "args": a})
        ok = client.post("/api/geo/field-health", json=body)
        assert ok.status_code == 200 and ok.json()["args"] == [LAT, LON, None]
        assert client.post("/api/geo/field-health", json={"lat": 999, "lon": 0}).status_code == 422
    finally:
        app.dependency_overrides.clear()
