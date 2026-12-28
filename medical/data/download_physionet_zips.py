"""Fast parallel HTTP Range (with streaming fallback) downloader + extractor
for PhysioNet open-access ZIP archives.
"""

from __future__ import annotations

import shutil
import threading
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Tuple
from urllib.parse import urljoin

import urllib3

WORK_DIR = Path("/Users/bokkadhanaraju/Documents/Nexora/ml_models/data")
NUM_WORKERS = 16

TARGETS: list[Tuple[str, str]] = [
    (
        "mitdb-1.0.0.zip",
        "https://physionet-open.s3.amazonaws.com/mitdb/mitdb-1.0.0.zip",
    ),
    (
        "eicu-crd-demo-2.0.1.zip",
        "https://physionet.org/content/eicu-crd-demo/get-zip/2.0.1/",
    ),
]


def _supports_range(http: urllib3.PoolManager, url: str) -> Tuple[str, int, bool]:
    r = http.request(
        "GET",
        url,
        headers={"Range": "bytes=0-1023"},
        preload_content=False,
        timeout=urllib3.Timeout(connect=10.0, read=20.0),
    )
    raw_resolved = r.geturl()
    final_url = urljoin(url, raw_resolved) if raw_resolved else url
    if not final_url.startswith("http"):
        final_url = url
    status = r.status
    cr = r.headers.get("Content-Range", "")
    cl = r.headers.get("Content-Length")
    r.release_conn()

    if status == 206 and "/" in cr:
        total = int(cr.split("/")[-1])
        return final_url, total, True
    if cl is not None:
        return final_url, int(cl), False
    head = http.request("HEAD", final_url)
    return final_url, int(head.headers["Content-Length"]), False


def _download_part(
    http: urllib3.PoolManager,
    url: str,
    parts_dir: Path,
    part_idx: int,
    start: int,
    end: int,
    progress: list[int],
    lock: threading.Lock,
) -> Path:
    part_path = parts_dir / f"part_{part_idx:02d}.bin"
    expected = end - start + 1
    existing = part_path.stat().st_size if part_path.exists() else 0
    if existing == expected:
        with lock:
            progress[0] += existing
        return part_path

    mode = "ab" if 0 < existing < expected else "wb"
    if existing >= expected:
        existing = 0
        mode = "wb"
    if existing > 0:
        with lock:
            progress[0] += existing

    for attempt in range(8):
        try:
            cur_start = start + existing
            resp = http.request(
                "GET",
                url,
                headers={"Range": f"bytes={cur_start}-{end}"},
                preload_content=False,
                timeout=urllib3.Timeout(connect=10.0, read=30.0),
            )
            if resp.status not in (200, 206):
                raise RuntimeError(f"HTTP {resp.status} on part {part_idx}")
            with open(part_path, mode) as f:
                for chunk in resp.stream(65536):
                    if not chunk:
                        continue
                    f.write(chunk)
                    existing += len(chunk)
                    with lock:
                        progress[0] += len(chunk)
            resp.release_conn()
            if existing == expected:
                return part_path
            mode = "ab"
        except Exception:
            time.sleep(min(2.0 * (attempt + 1), 10.0))
            mode = "ab"
            existing = part_path.stat().st_size if part_path.exists() else 0
    raise RuntimeError(f"Failed part {part_idx} ({existing}/{expected})")


def download_and_extract(zip_name: str, url: str) -> None:
    http = urllib3.PoolManager(num_pools=4, maxsize=NUM_WORKERS + 4)
    final_url, total_size, can_range = _supports_range(http, url)
    zip_path = WORK_DIR / zip_name
    parts_dir = WORK_DIR / f".parts_{zip_name}"

    print(
        f"\n=== {zip_name} ===\n"
        f"Resolved URL: {final_url}\n"
        f"Size: {total_size / (1024**2):.2f} MiB ({total_size:,} bytes) | "
        f"Mode: {'16-stream Range' if can_range else 'single-stream'}",
        flush=True,
    )

    if not (zip_path.exists() and zip_path.stat().st_size == total_size):
        t0 = time.monotonic()
        if can_range:
            parts_dir.mkdir(parents=True, exist_ok=True)
            chunk_size = total_size // NUM_WORKERS
            ranges = [
                (i, i * chunk_size, total_size - 1 if i == NUM_WORKERS - 1 else (i + 1) * chunk_size - 1)
                for i in range(NUM_WORKERS)
            ]
            progress = [0]
            lock = threading.Lock()
            done_flag = threading.Event()

            def reporter() -> None:
                while not done_flag.wait(3.0):
                    with lock:
                        cur = progress[0]
                    elapsed = max(time.monotonic() - t0, 1e-6)
                    avg = cur / elapsed
                    eta = (total_size - cur) / max(avg, 1.0)
                    print(
                        f"[{zip_name}] {100.0 * cur / total_size:5.1f}% | "
                        f"{cur / (1024**2):6.1f}/{total_size / (1024**2):.1f} MiB | "
                        f"avg={avg / (1024**2):.2f} MB/s | ETA={eta:.0f}s",
                        flush=True,
                    )

            rep = threading.Thread(target=reporter, daemon=True)
            rep.start()
            try:
                with ThreadPoolExecutor(max_workers=NUM_WORKERS) as ex:
                    futs = [
                        ex.submit(_download_part, http, final_url, parts_dir, i, s, e, progress, lock)
                        for i, s, e in ranges
                    ]
                    for fut in as_completed(futs):
                        fut.result()
            finally:
                done_flag.set()
                rep.join(timeout=1.0)

            with open(zip_path, "wb") as out_f:
                for i in range(NUM_WORKERS):
                    with open(parts_dir / f"part_{i:02d}.bin", "rb") as in_f:
                        shutil.copyfileobj(in_f, out_f, length=4 * 1024 * 1024)
            shutil.rmtree(parts_dir, ignore_errors=True)
        else:
            resp = http.request("GET", final_url, preload_content=False, timeout=urllib3.Timeout(connect=10.0, read=60.0))
            cur = 0
            last_print = t0
            with open(zip_path, "wb") as out_f:
                for chunk in resp.stream(131072):
                    if not chunk:
                        continue
                    out_f.write(chunk)
                    cur += len(chunk)
                    now = time.monotonic()
                    if now - last_print >= 3.0:
                        avg = cur / max(now - t0, 1e-6)
                        eta = (total_size - cur) / max(avg, 1.0)
                        print(
                            f"[{zip_name}] {100.0 * cur / total_size:5.1f}% | "
                            f"{cur / (1024**2):6.1f}/{total_size / (1024**2):.1f} MiB | "
                            f"avg={avg / (1024**2):.2f} MB/s | ETA={eta:.0f}s",
                            flush=True,
                        )
                        last_print = now
            resp.release_conn()

        elapsed = time.monotonic() - t0
        print(
            f"[{zip_name}] Download complete in {elapsed:.1f}s "
            f"(avg {(total_size / (1024**2)) / max(elapsed, 1e-6):.2f} MB/s)",
            flush=True,
        )

    assert zip_path.stat().st_size == total_size, f"{zip_name} size mismatch!"
    print(f"[{zip_name}] Extracting into {WORK_DIR} ...", flush=True)
    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(WORK_DIR)
    print(f"[{zip_name}] Extraction complete!", flush=True)


def main() -> None:
    WORK_DIR.mkdir(parents=True, exist_ok=True)
    for name, url in TARGETS:
        download_and_extract(name, url)
    print("\nALL DATASETS READY IN", WORK_DIR, flush=True)


if __name__ == "__main__":
    main()
