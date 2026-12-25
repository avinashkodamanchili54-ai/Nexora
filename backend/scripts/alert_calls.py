"""Shows which alert calls are due and what the farmer would hear. Calls nobody.

    ../.venv/bin/python scripts/alert_calls.py
    ../.venv/bin/python scripts/alert_calls.py --call     really rings them. Uses phone and Sarvam credit
"""

import sys
from pathlib import Path

from dotenv import load_dotenv

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
load_dotenv(Path(__file__).resolve().parent.parent / ".env")

from app.services import alert_calls  # noqa: E402

print("Exotel settings:", "complete" if alert_calls.exotel() else "missing", "| ALERT_CALLS:", "on" if alert_calls.switched_on() else "off")
if "--call" in sys.argv:
    print("Calls made:", alert_calls.run_due())
else:
    due = alert_calls.plan()
    print("Calls due now:", len(due), f"(only between {alert_calls.FIRST_HOUR}:00 and {alert_calls.LAST_HOUR}:00)")
    for call in due:
        print(f"\nNumber ending {call['phone'][-4:]}:\n{call['words']}")
