"""Reproducibility & Data Versioning Utilities (/reproducible-ml)."""

import hashlib
import json
import os
import random
from pathlib import Path
import numpy as np
import torch


def seed_everything(seed: int = 42) -> None:
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def get_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def write_manifest(data_dir: Path, manifest_path: Path) -> dict:
    manifest = {}
    for p in sorted(data_dir.rglob("*")):
        if p.is_file() and p != manifest_path:
            manifest[str(p.relative_to(data_dir))] = {
                "sha256": sha256_file(p),
                "bytes": p.stat().st_size,
            }
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(json.dumps(manifest, indent=2))
    return manifest
