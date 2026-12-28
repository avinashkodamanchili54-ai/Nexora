"""Fast 16-stream parallel HTTP Range downloader + extractor for PhysioNet PTB-XL v1.0.3."""

from __future__ import annotations

import os
import shutil
import threading
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import urllib3

URL = "https://physionet-open.s3.amazonaws.com/ptb-xl/ptb-xl-1.0.3.zip"
WORK_DIR = Path("/Users/bokkadhanaraju/Documents/Nexora/ml_models/data")
PARTS_DIR = WORK_DIR / ".ptbxl_parts"
ZIP_PATH = WORK_DIR / "ptb-xl-1.0.3.zip"
EXTRACT_DIR = WORK_DIR / "ptb-xl-1.0.3"
NUM_WORKERS = 16


def download_part(
    http: urllib3.PoolManager,
    part_idx: int,
    start: int,
    end: int,
    progress: list[int],
    lock: threading.Lock,
) -> Path:
    part_path = PARTS_DIR / f"part_{part_idx:02d}.bin"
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
                URL,
                headers={"Range": f"bytes={cur_start}-{end}"},
                preload_content=False,
                timeout=urllib3.Timeout(connect=10.0, read=30.0),
            )
            if resp.status not in (200, 206):
                raise RuntimeError(f"HTTP {resp.status} for part {part_idx}")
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
    raise RuntimeError(f"Failed downloading part {part_idx} ({existing}/{expected} bytes)")


def main() -> None:
    WORK_DIR.mkdir(parents=True, exist_ok=True)
    PARTS_DIR.mkdir(parents=True, exist_ok=True)

    http = urllib3.PoolManager(num_pools=4, maxsize=NUM_WORKERS + 4)
    head = http.request("HEAD", URL)
    total_size = int(head.headers["Content-Length"])
    print(f"Target: {URL}")
    print(f"Total size: {total_size / (1024**3):.2f} GiB ({total_size:,} bytes) | Workers: {NUM_WORKERS}")

    if not (ZIP_PATH.exists() and ZIP_PATH.stat().st_size == total_size):
        chunk_size = total_size // NUM_WORKERS
        ranges = []
        for i in range(NUM_WORKERS):
            s = i * chunk_size
            e = total_size - 1 if i == NUM_WORKERS - 1 else (i + 1) * chunk_size - 1
            ranges.append((i, s, e))

        progress = [0]
        lock = threading.Lock()
        done_flag = threading.Event()
        t0 = time.monotonic()

        def reporter() -> None:
            last_bytes = 0
            last_t = t0
            while not done_flag.wait(3.0):
                now = time.monotonic()
                with lock:
                    cur = progress[0]
                dt = max(now - last_t, 1e-6)
                inst_bps = (cur - last_bytes) / dt
                avg_bps = cur / max(now - t0, 1e-6)
                pct = 100.0 * cur / total_size
                eta_s = (total_size - cur) / max(avg_bps, 1.0)
                print(
                    f"[{pct:5.1f}%] {cur / (1024**2):7.1f} / {total_size / (1024**2):.1f} MB | "
                    f"inst={inst_bps / (1024**2):.2f} MB/s | avg={avg_bps / (1024**2):.2f} MB/s | "
                    f"ETA={eta_s:.0f}s",
                    flush=True,
                )
                last_bytes = cur
                last_t = now

        rep_thread = threading.Thread(target=reporter, daemon=True)
        rep_thread.start()

        try:
            with ThreadPoolExecutor(max_workers=NUM_WORKERS) as ex:
                futs = [
                    ex.submit(download_part, http, i, s, e, progress, lock)
                    for i, s, e in ranges
                ]
                for fut in as_completed(futs):
                    fut.result()
        finally:
            done_flag.set()
            rep_thread.join(timeout=1.0)

        elapsed = time.monotonic() - t0
        print(
            f"Download finished in {elapsed:.1f}s (avg {(total_size / (1024**2)) / max(elapsed, 1e-6):.2f} MB/s). Merging parts...",
            flush=True,
        )
        with open(ZIP_PATH, "wb") as out_f:
            for i in range(NUM_WORKERS):
                part_p = PARTS_DIR / f"part_{i:02d}.bin"
                with open(part_p, "rb") as in_f:
                    shutil.copyfileobj(in_f, out_f, length=4 * 1024 * 1024)
        shutil.rmtree(PARTS_DIR, ignore_errors=True)
    else:
        print(f"ZIP already complete at {ZIP_PATH}")

    assert ZIP_PATH.stat().st_size == total_size, "ZIP size mismatch!"
    print(f"Extracting {ZIP_PATH} into {WORK_DIR} ...", flush=True)
    with zipfile.ZipFile(ZIP_PATH, "r") as zf:
        zf.extractall(WORK_DIR)
    # Remove partial earlier wget tree if present
    old_wget_dir = WORK_DIR / "physionet.org"
    if old_wget_dir.exists():
        shutil.rmtree(old_wget_dir, ignore_errors=True)
    print(f"Done! Extracted files ready inside {WORK_DIR}", flush=True)


if __name__ == "__main__":
    main()
