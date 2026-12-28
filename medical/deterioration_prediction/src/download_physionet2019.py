"""Fast Direct Open-Access Downloader for PhysioNet Challenge 2019 (40,336 ICU Patients)."""

from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
import threading
import requests
from requests.adapters import HTTPAdapter

BASE_URL = "https://physionet-open.s3.amazonaws.com/challenge-2019/1.0.0/training"
ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = ROOT / "data" / "raw"

_tls = threading.local()


def get_session() -> requests.Session:
    if not hasattr(_tls, "sess"):
        s = requests.Session()
        adapter = HTTPAdapter(pool_connections=64, pool_maxsize=64, max_retries=3)
        s.mount("https://", adapter)
        _tls.sess = s
    return _tls.sess


def build_items() -> list[tuple[str, str]]:
    items = [("training_setA", f"p{i:06d}.psv") for i in range(1, 20337)]
    items += [("training_setB", f"p{i:06d}.psv") for i in range(100001, 120001)]
    return items


def download_one(item: tuple[str, str]) -> tuple[bool, str | None]:
    folder, fname = item
    dest = RAW_DIR / folder / fname
    if dest.exists() and dest.stat().st_size > 0:
        return False, None
    url = f"{BASE_URL}/{folder}/{fname}"
    try:
        r = get_session().get(url, timeout=20)
        if r.status_code == 200:
            dest.write_bytes(r.content)
            return True, None
        return False, f"{folder}/{fname}: HTTP {r.status_code}"
    except Exception as exc:
        return False, f"{folder}/{fname}: {exc}"


def main():
    (RAW_DIR / "training_setA").mkdir(parents=True, exist_ok=True)
    (RAW_DIR / "training_setB").mkdir(parents=True, exist_ok=True)
    items = build_items()
    print(f"Downloading {len(items)} PhysioNet 2019 .psv files with 48 threads...", flush=True)

    downloaded, errors = 0, 0
    with ThreadPoolExecutor(max_workers=48) as pool:
        futs = [pool.submit(download_one, it) for it in items]
        for idx, f in enumerate(as_completed(futs), 1):
            ok, err = f.result()
            if ok:
                downloaded += 1
            if err:
                errors += 1
            if idx % 2000 == 0 or idx == len(items):
                print(f"  Progress: {idx}/{len(items)} | downloaded={downloaded} | errors={errors}", flush=True)

    set_a = len(list((RAW_DIR / "training_setA").glob("*.psv")))
    set_b = len(list((RAW_DIR / "training_setB").glob("*.psv")))
    print(f"DONE! training_setA={set_a} | training_setB={set_b} | Total={set_a + set_b}", flush=True)


if __name__ == "__main__":
    main()
