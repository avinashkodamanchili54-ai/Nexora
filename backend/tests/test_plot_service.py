import sqlite3
import struct

import pytest

from app.services.plot_service import PlotService, PlotsUnavailable, contains, number_key, number_keys, rings


def square(lon, lat, d=0.001):
    pts = [(lon, lat), (lon + d, lat), (lon + d, lat + d), (lon, lat + d), (lon, lat)]
    return struct.pack("<BIII", 1, 3, 1, 5) + b"".join(struct.pack("<2d", *p) for p in pts)


@pytest.fixture
def plots(tmp_path):
    path = tmp_path / "p.db"
    db = sqlite3.connect(path)
    db.executescript("""CREATE TABLE villages (id INTEGER, district TEXT, mandal TEXT, village TEXT);
        CREATE TABLE plots (id INTEGER, label TEXT, shape BLOB); CREATE TABLE keys (village INTEGER, key TEXT, plot INTEGER);
        INSERT INTO villages VALUES (1,'Guntur','Tenali','A'),(2,'Guntur','Tenali','B');""")
    for i, (v, label) in enumerate([(1, "45"), (2, "45"), (1, "7/A"), (1, "7-B"), (1, "12&13"), (1, "70")]):
        db.execute("INSERT INTO plots VALUES (?,?,?)", (i, label, square(80 + i / 100, 16)))
        db.executemany("INSERT INTO keys VALUES (?,?,?)", [(v, k, i) for k in number_keys(label)])
    db.commit(); db.close()
    return PlotService(path)


def test_one_number_written_many_ways():
    assert {number_key(x) for x in ("45-a", "45 A", "45\\A", "045/A", "45A")} == {"45/A"}
    assert number_keys("12 & 13") == ["12", "13"]


def labels(result):
    return result["match"], [p["label"] for p in result["plots"]]


def test_find(plots):
    ask = lambda n, v="A": plots.find("guntur", "TENALI", v, n)  # noqa: E731
    assert labels(ask("45")) == ("exact", ["45"])
    assert ask("45")["plots"][0]["lon"] != ask("45", "B")["plots"][0]["lon"]  # same number, other village
    assert labels(ask("7")) == ("parts", ["7/A", "7-B"])  # and never plot 70
    assert labels(ask("45/2")) == ("whole", ["45"])
    assert labels(ask("13")) == ("exact", ["12&13"])
    assert labels(ask("12/13")) == ("whole", ["12&13"])
    for bad in ("999", "", "x", "' OR 1=1"):
        assert labels(ask(bad)) == ("none", [])


def test_shape_and_missing_map(plots, tmp_path):
    p = plots.find("Guntur", "Tenali", "A", "45")["plots"][0]
    assert (p["lat"], p["lon"]) == (16.0005, 80.0005) and 2.8 < p["acres"] < 3.0
    assert contains(p["boundary"], 16.0005, 80.0005) and not contains(p["boundary"], 16.01, 80.0005)
    multi = struct.pack("<BII", 1, 6, 2) + square(80, 16) + square(81, 16, 0.002)
    assert rings(multi)[0][0] == (81, 16)
    with pytest.raises(PlotsUnavailable):
        PlotService(tmp_path / "none.db").districts()


def test_what_is_at_a_point(plots):
    assert plots.at(16.0005, 80.0005) == [dict(label="45", village="A", mandal="Tenali", district="Guntur")]
    assert plots.at(17, 80) == []
    assert plots.places("guntur") == [("A", "Tenali"), ("B", "Tenali")]


def test_why_a_number_is_missing(plots):
    assert plots.coverage("Guntur", "Tenali", "A", "60/1") == dict(count=5, highest=70, nearest=[12, 13, 45, 70])
    assert plots.coverage("Guntur", "Tenali", "A", "x")["nearest"] == []


def test_village_is_found_without_its_district(plots):
    with sqlite3.connect(plots.path) as db:
        db.execute("INSERT INTO villages VALUES (3,'Guntur','Tenali','Kolakalur')")
    for text in ("kolakalur", "Kolakaluru", "kolak", "Kola Kalur", "Kolakalor"):
        assert plots.search_village(text)[0] == ("Kolakalur", "Tenali", "Guntur"), text
    assert plots.search_village("zzzz") == [] and plots.search_village("") == []
