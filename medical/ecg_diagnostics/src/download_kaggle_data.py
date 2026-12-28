"""Fast parallel Kaggle downloader for PTB-XL 1.0.3 and MIT-BIH 1.0.0 from PhysioNet S3."""

from __future__ import annotations

import shutil
import threading
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Tuple

import urllib3

NUM_WORKERS = 16
TARGETS: list[Tuple[str, str, str]] = [
    (
        "ptb-xl-1.0.3.zip",
        "https://physionet-open.s3.amazonaws.com/ptb-xl/ptb-xl-1.0.3.zip",
        "ptb-xl-a-large-publicly-available-electrocardiography-dataset-1.0.3",
    ),
    (
        "mitdb-1.0.0.zip",
        "https://physionet-open.s3.amazonaws.com/mitdb/mitdb-1.0.0.zip",
        "mit-bih-arrhythmia-database-1.0.0",
    ),
]


def _download_part(http: urllib3.PoolManager, url: str, pdir: Path, idx: int, s: int, e: int, prog: list[int], lock: threading.Lock) -> None:
    pp = pdir / f"part_{idx:02d}.bin"
    exp = e - s + 1
    for _ in range(6):
        try:
            resp = http.request("GET", url, headers={"Range": f"bytes={s}-{e}"}, preload_content=False, timeout=urllib3.Timeout(connect=10.0, read=30.0))
            with open(pp, "wb") as f:
                for ch in resp.stream(65536):
                    if ch:
                        f.write(ch)
                        with lock:
                            prog[0] += len(ch)
            resp.release_conn()
            if pp.stat().st_size == exp:
                return
        except Exception:
            time.sleep(2.0)
    raise RuntimeError(f"Failed part {idx}")


def main() -> None:
    data_dir = Path(__file__).resolve().parent.parent / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    http = urllib3.PoolManager(num_pools=4, maxsize=NUM_WORKERS + 4)

    for zname, url, folder_name in TARGETS:
        if (data_dir / folder_name).exists():
            print(f"Already present: {data_dir / folder_name}")
            continue
        head = http.request("HEAD", url)
        total = int(head.headers["Content-Length"])
        print(f"Downloading {zname} ({total / (1024**2):.1f} MiB)...", flush=True)
        pdir = data_dir / f".parts_{zname}"
        pdir.mkdir(parents=True, exist_ok=True)
        chunk = total // NUM_WORKERS
        ranges = [(i, i * chunk, total - 1 if i == NUM_WORKERS - 1 else (i + 1) * chunk - 1) for i in range(NUM_WORKERS)]
        prog = [0]
        lock = threading.Lock()
        t0 = time.monotonic()
        with ThreadPoolExecutor(max_workers=NUM_WORKERS) as ex:
            futs = [ex.submit(_download_part, http, url, pdir, i, s, e, prog, lock) for i, s, e in ranges]
            for fut in as_completed(futs):
                fut.result()
        zpath = data_dir / zname
        with open(zpath, "wb") as out_f:
            for i in range(NUM_WORKERS):
                with open(pdir / f"part_{i:02d}.bin", "rb") as in_f:
                    shutil.copyfileobj(in_f, out_f, length=4 * 1024 * 1024)
        shutil.rmtree(pdir, ignore_errors=True)
        print(f"Downloaded {zname} in {time.monotonic() - t0:.1f}s. Extracting...", flush=True)
        with zipfile.ZipFile(zpath, "r") as zf:
            zf.extractall(data_dir)
        zpath.unlink(missing_ok=True)
        print(f"Extracted -> {data_dir / folder_name}", flush=True)


if __name__ == "__main__":
    main()
