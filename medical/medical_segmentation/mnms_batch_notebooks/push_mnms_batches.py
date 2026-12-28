"""Generate and push 4 separate CPU-only Kaggle notebooks that each download one M&Ms Drive batch
directly into its own private Kaggle dataset (zero GPU quota, zero local bytes, resume + retry).

Tip: Run ONE batch notebook at a time on Kaggle to avoid Google Drive per-IP rate limits.
"""

from __future__ import annotations

import json
import os
import shutil
import sys
from pathlib import Path

os.environ["KAGGLE_USERNAME"] = "dhanarajubokka"
os.environ["KAGGLE_API_TOKEN"] = os.environ.get(
    "KAGGLE_API_TOKEN", "KEY_REMOVED9c1b80cb7bf6"
)

import kaggle

USER = "dhanarajubokka"
TOKEN = os.environ["KAGGLE_API_TOKEN"]
OUT_ROOT = Path("/Users/bokkadhanaraju/Documents/Nexora/ml_models/medical_segmentation/mnms_batch_notebooks")

BATCHES = [
    {
        "kernel_slug": "mnms-dl-training",
        "dataset_slug": "mnms-training",
        "title": "M&Ms Batch 1 - Training",
        "folders": [("Training", "13FTHEFBwltssKG6l-HPbAdAbk5WAuiri")],
        "files": [],
    },
    {
        "kernel_slug": "mnms-dl-testing-b1",
        "dataset_slug": "mnms-testing-b1",
        "title": "M&Ms Batch 2 - Testing Batch 1",
        "folders": [("Testing_Batch1", "1wc4YQnQ8mNCHdi6gP54AJAIFSDAK1jNc")],
        "files": [],
    },
    {
        "kernel_slug": "mnms-dl-testing-b2",
        "dataset_slug": "mnms-testing-b2",
        "title": "M&Ms Batch 3 - Testing Batch 2",
        "folders": [("Testing_Batch2", "1ZscJpMSO77mWurGfSnT0sSDkOMBWMIzT")],
        "files": [],
    },
    {
        "kernel_slug": "mnms-dl-val-csv",
        "dataset_slug": "mnms-val-csv",
        "title": "M&Ms Batch 4 - Validation + CSV",
        "folders": [("Validation", "1Pgt4G7mnMdhgjAVckvNH_XxZg3CME0Eh")],
        "files": [("mnms_dataset_information.csv", "10WHXiyyTEMpHUx4FSGTA3N75f5mJmilr")],
    },
]


def build_notebook(b: dict) -> dict:
    code = [
        "import json, os, shutil, subprocess, sys, time\n",
        "from pathlib import Path\n",
        "\n",
        'subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-U", "gdown", "kaggle"], check=True)\n',
        "import gdown\n",
        "\n",
        "# Prefer Kaggle Secrets (recommended) and fall back to env var / token\n",
        f'os.environ["KAGGLE_USERNAME"] = "{USER}"\n',
        "try:\n",
        "    from kaggle_secrets import UserSecretsClient\n",
        '    _tok = UserSecretsClient().get_secret("KAGGLE_API_TOKEN")\n',
        "    if _tok:\n",
        '        os.environ["KAGGLE_API_TOKEN"] = _tok\n',
        "except Exception:\n",
        "    pass\n",
        f'os.environ.setdefault("KAGGLE_API_TOKEN", "{TOKEN}")\n',
        "\n",
        "def dl_folder_with_retry(folder_id: str, dest: Path, max_retries: int = 4) -> None:\n",
        "    dest.mkdir(parents=True, exist_ok=True)\n",
        "    last_err = None\n",
        "    for attempt in range(1, max_retries + 1):\n",
        "        try:\n",
        '            print(f"[Attempt {attempt}/{max_retries}] Downloading folder {folder_id} -> {dest}", flush=True)\n',
        "            gdown.download_folder(\n",
        "                id=folder_id,\n",
        "                output=str(dest),\n",
        "                quiet=False,\n",
        "                use_cookies=False,\n",
        "                remaining_ok=True,\n",
        "                resume=True,\n",
        "            )\n",
        '            n_files = sum(1 for p in dest.rglob("*") if p.is_file())\n',
        '            mb = sum(p.stat().st_size for p in dest.rglob("*") if p.is_file()) / (1024 * 1024)\n',
        '            print(f"OK: {n_files} file(s), {mb:.1f} MB in {dest}", flush=True)\n',
        "            if n_files > 0:\n",
        "                return\n",
        "        except Exception as e:\n",
        "            last_err = e\n",
        "            wait = 20 * attempt\n",
        '            print(f"WARN attempt {attempt} failed: {e} | sleeping {wait}s before resume retry...", flush=True)\n',
        "            time.sleep(wait)\n",
        '    n_files = sum(1 for p in dest.rglob("*") if p.is_file())\n',
        "    if n_files == 0:\n",
        '        raise RuntimeError(f"Failed to download folder {folder_id} after {max_retries} attempts: {last_err}")\n',
        '    print(f"PARTIAL OK: proceeding with {n_files} downloaded file(s). Last err: {last_err}", flush=True)\n',
        "\n",
        "def dl_file_with_retry(file_id: str, out_path: Path, max_retries: int = 4) -> None:\n",
        "    last_err = None\n",
        "    for attempt in range(1, max_retries + 1):\n",
        "        try:\n",
        '            print(f"[Attempt {attempt}/{max_retries}] Downloading file {file_id} -> {out_path}", flush=True)\n',
        "            gdown.download(\n",
        "                id=file_id,\n",
        "                output=str(out_path),\n",
        "                quiet=False,\n",
        "                use_cookies=False,\n",
        "                resume=True,\n",
        "            )\n",
        "            if out_path.exists() and out_path.stat().st_size > 0:\n",
        '                print(f"OK: {out_path.name} ({out_path.stat().st_size} bytes)", flush=True)\n',
        "                return\n",
        "        except Exception as e:\n",
        "            last_err = e\n",
        "            wait = 15 * attempt\n",
        '            print(f"WARN attempt {attempt} failed: {e} | sleeping {wait}s...", flush=True)\n',
        "            time.sleep(wait)\n",
        '    raise RuntimeError(f"Failed to download file {file_id} after {max_retries} attempts: {last_err}")\n',
        "\n",
        f'STAGE = Path("/tmp/{b["dataset_slug"]}")\n',
        "STAGE.mkdir(parents=True, exist_ok=True)\n",
        "\n",
    ]

    for sub_name, fid in b["folders"]:
        code.append(f'dl_folder_with_retry("{fid}", STAGE / "{sub_name}")\n')
    for fname, fid in b["files"]:
        code.append(f'dl_file_with_retry("{fid}", STAGE / "{fname}")\n')

    code.extend(
        [
            '\nall_files = [p for p in STAGE.rglob("*") if p.is_file() and p.name != "dataset-metadata.json"]\n',
            "total_mb = sum(p.stat().st_size for p in all_files) / (1024 * 1024)\n",
            'print(f"TOTAL STAGED: {len(all_files)} file(s), {total_mb:.1f} MB", flush=True)\n',
            "if len(all_files) == 0:\n",
            '    raise RuntimeError("No files downloaded! Check Drive sharing = Anyone with the link (Viewer).")\n',
            "\n",
            "meta = {\n",
            f'    "title": "{b["dataset_slug"]}",\n',
            f'    "id": "{USER}/{b["dataset_slug"]}",\n',
            '    "licenses": [{"name": "CC0-1.0"}],\n',
            "}\n",
            '(STAGE / "dataset-metadata.json").write_text(json.dumps(meta, indent=2))\n',
            "\n",
            'res = subprocess.run(["kaggle", "datasets", "create", "-p", str(STAGE), "--dir-mode", "zip"], capture_output=True, text=True)\n',
            'print("CREATE RC:", res.returncode)\n',
            "print(res.stdout)\n",
            "print(res.stderr)\n",
            'if res.returncode != 0 and "already in use" in (res.stdout + res.stderr).lower():\n',
            f'    res2 = subprocess.run(["kaggle", "datasets", "version", "-p", str(STAGE), "-m", "Update {b["dataset_slug"]}", "--dir-mode", "zip"], capture_output=True, text=True)\n',
            '    print("VERSION RC:", res2.returncode)\n',
            "    print(res2.stdout)\n",
            "    print(res2.stderr)\n",
            "    if res2.returncode != 0:\n",
            '        raise RuntimeError("kaggle datasets version failed")\n',
            "elif res.returncode != 0:\n",
            '    raise RuntimeError("kaggle datasets create failed")\n',
            f'print("SUCCESS: https://www.kaggle.com/datasets/{USER}/{b["dataset_slug"]}", flush=True)\n',
        ]
    )

    return {
        "cells": [
            {
                "cell_type": "markdown",
                "metadata": {},
                "source": [
                    f"# {b['title']} (CPU-Only -> Kaggle Dataset)\n\n"
                    f"Downloads strictly this batch from Google Drive (`resume=True` + retry backoff) into private Kaggle Dataset `{USER}/{b['dataset_slug']}` with **zero GPU usage**.\n\n"
                    "> Run **one batch notebook at a time** to avoid Google Drive per-IP rate limits."
                ],
            },
            {
                "cell_type": "code",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": code,
            },
        ],
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "version": "3.11.0"},
        },
        "nbformat": 4,
        "nbformat_minor": 4,
    }


def main() -> None:
    only_slugs = set(sys.argv[1:]) if len(sys.argv) > 1 else None
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    for b in BATCHES:
        bdir = OUT_ROOT / b["kernel_slug"]
        if bdir.exists():
            shutil.rmtree(bdir)
        bdir.mkdir(parents=True)
        nb_path = bdir / f"{b['kernel_slug']}.ipynb"
        nb_path.write_text(json.dumps(build_notebook(b), indent=2))
        meta = {
            "id": f"{USER}/{b['kernel_slug']}",
            "title": b["kernel_slug"],
            "code_file": nb_path.name,
            "language": "python",
            "kernel_type": "notebook",
            "is_private": True,
            "enable_gpu": False,
            "enable_internet": True,
            "dataset_sources": [],
            "competition_sources": [],
            "kernel_sources": [],
        }
        (bdir / "kernel-metadata.json").write_text(json.dumps(meta, indent=2))
        if only_slugs is None or b["kernel_slug"] in only_slugs:
            resp = kaggle.api.kernels_push(str(bdir))
            print(f"PUSHED {b['kernel_slug']}: {resp}")
            st = kaggle.api.kernels_status(f"{USER}/{b['kernel_slug']}")
            print(f"STATUS {b['kernel_slug']}: {st}")
        else:
            print(f"SAVED (not pushed yet): {b['kernel_slug']}")


if __name__ == "__main__":
    main()
