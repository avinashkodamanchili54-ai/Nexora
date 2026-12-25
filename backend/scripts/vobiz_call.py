"""Ring one phone through a free Vobiz trial and connect it to Krishi Sakhi.

Only call someone who has agreed. Run from the backend folder, with the phone server and tunnel on:
    ../.venv/bin/python scripts/vobiz_call.py +91XXXXXXXXXX
"""

import os
import re
import sys
from pathlib import Path

import httpx
from dotenv import load_dotenv

API = "https://api.vobiz.ai/api/v1"
NAMES = ["VOBIZ_AUTH_ID", "VOBIZ_AUTH_TOKEN", "VOBIZ_NUMBER", "PHONE_PUBLIC_URL"]


def main(args) -> str:
    """Returns the call id, or stops with a plain reason."""
    auth_id, token, sender, url = values = [os.getenv(n, "").strip() for n in NAMES]
    missing = [n for n, v in zip(NAMES, values) if not v]
    if missing:
        sys.exit("Fill these in backend/.env first: " + ", ".join(missing))
    if len(args) != 1 or not re.fullmatch(r"\+91[6-9]\d{9}", args[0]):
        sys.exit("Give one Indian mobile number, like +919876543210")
    url = url.rstrip("/")
    try:
        httpx.get(f"{url}/health", timeout=10).raise_for_status()
        with httpx.Client(headers={"X-Auth-ID": auth_id, "X-Auth-Token": token}, timeout=20) as vobiz:
            account = vobiz.get(f"{API}/auth/me")
            if account.status_code != 200:
                sys.exit(f"Vobiz did not accept the login: {account.status_code} {account.text[:300]}")
            if account.json().get("is_trial_account") is not True:
                sys.exit("Vobiz does not say this is a free trial account, so the call could cost money. Not calling.")
            call = vobiz.post(f"{API}/Account/{auth_id}/Call/", json={
                "from": sender.lstrip("+"), "to": args[0].lstrip("+"), "answer_url": f"{url}/vobiz/answer",
                "answer_method": "POST", "time_limit": 180, "ring_timeout": 30,
            })
    except httpx.HTTPError as exc:
        sys.exit(f"Could not connect: {exc}")
    if call.status_code >= 300:
        sys.exit(f"Vobiz refused the call: {call.status_code} {call.text[:300]}")
    return str(call.json().get("request_uuid"))


if __name__ == "__main__":
    load_dotenv(Path(__file__).resolve().parent.parent / ".env")
    print("Vobiz accepted the call. It should ring now. Call id:", main(sys.argv[1:]))
