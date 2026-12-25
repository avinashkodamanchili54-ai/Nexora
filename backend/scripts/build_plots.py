"""Build local_data/ap_plots.db, which finds a plot by village and survey number.

Needs pyarrow, which the app itself does not:  python scripts/build_plots.py APSAC_AP_Cadastrals.parquet
File: https://github.com/ramSeraph/indian_cadastrals/releases/tag/andhra-pradesh (CC0; credit DataMeet and APSAC)
"""
import os
import sqlite3
import sys
from pathlib import Path

import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app.services.plot_service import DB, number_keys, rings  # noqa: E402


def build(source, target=DB):
    tmp = Path(f"{target}.new")
    tmp.unlink(missing_ok=True)
    db = sqlite3.connect(tmp)
    db.executescript("""PRAGMA journal_mode=OFF; PRAGMA synchronous=OFF;
        CREATE TABLE villages (id INTEGER PRIMARY KEY, district TEXT, mandal TEXT, village TEXT);
        CREATE TABLE plots (id INTEGER PRIMARY KEY, label TEXT, shape BLOB);
        CREATE TABLE keys (village INTEGER, key TEXT, plot INTEGER, PRIMARY KEY (village, key, plot)) WITHOUT ROWID;""")
    ids, n, skipped = {}, 0, 0
    cols = ["d_name", "m_name", "v_name", "parcel_num", "geometry"]
    for batch in pq.ParquetFile(source).iter_batches(batch_size=20000, columns=cols):
        plots, keys = [], []
        for d, m, v, label, shape in zip(*(batch.column(c).to_pylist() for c in cols)):
            names, found = tuple(" ".join((x or "").split()) for x in (d, m, v)), number_keys(label)
            try:
                ok = all(names) and found and shape and rings(shape)
            except Exception:
                ok = False
            if not ok:
                skipped += 1; continue
            n += 1
            village = ids.setdefault(tuple(x.casefold() for x in names), (len(ids) + 1, names))[0]
            plots.append((n, label.strip(), shape)); keys += [(village, k, n) for k in found]
        db.executemany("INSERT INTO plots VALUES (?,?,?)", plots)
        db.executemany("INSERT INTO keys VALUES (?,?,?)", keys)
    db.executemany("INSERT INTO villages VALUES (?,?,?,?)", [(i, *names) for i, names in ids.values()])
    db.commit(); db.close()
    os.replace(tmp, target)
    print(f"{n} plots in {len(ids)} villages, {skipped} skipped, {target.stat().st_size / 1e6:.0f} MB")


if __name__ == "__main__":
    build(sys.argv[1])
