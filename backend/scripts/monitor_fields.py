"""Runs the daily satellite check once, now. The server also does this by itself while it is running.

    ../.venv/bin/python scripts/monitor_fields.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.services.field_monitor import check_all  # noqa: E402

counts = check_all()
print(", ".join(f"{n} {what}" for what, n in counts.items()) or "No field has daily checks turned on.")
sys.exit(1 if counts.get("failed") else 0)
