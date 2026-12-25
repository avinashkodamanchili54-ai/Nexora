"""Ring one phone from the Twilio trial and connect it to Krishi Sakhi.

Only call someone who has agreed. Run from the backend folder, with the phone server and tunnel on:
    ../.venv/bin/python scripts/twilio_call.py +91XXXXXXXXXX
"""

import os
import re
import sys
import urllib.request
from pathlib import Path

from dotenv import load_dotenv
from twilio.base.exceptions import TwilioRestException
from twilio.rest import Client

load_dotenv(Path(__file__).resolve().parent.parent / ".env")
names = ["TWILIO_ACCOUNT_SID", "TWILIO_AUTH_TOKEN", "TWILIO_NUMBER", "PHONE_PUBLIC_URL"]
sid, token, sender, url = values = [os.getenv(n, "").strip() for n in names]
missing = [n for n, v in zip(names, values) if not v]
if missing:
    sys.exit("Fill these in backend/.env first: " + ", ".join(missing))
if len(sys.argv) != 2 or not re.fullmatch(r"\+91[6-9]\d{9}", sys.argv[1]):
    sys.exit("Give one Indian mobile number, like +919876543210")

url = url.rstrip("/")
try:
    urllib.request.urlopen(f"{url}/health", timeout=10).close()
except OSError as exc:
    sys.exit(f"The phone server cannot be reached from the internet: {exc}")

client = Client(sid, token)
try:
    account = client.api.accounts(sid).fetch()
    if account.type != "Trial":
        sys.exit("This is a paid Twilio account, so the call would cost money. Not calling.")
    call = client.calls.create(to=sys.argv[1], from_=sender, url=f"{url}/twilio/start", timeout=30, time_limit=180)
    print("Ringing. Twilio call id:", call.sid)
except TwilioRestException as exc:
    sys.exit(f"Twilio refused: {exc.code} {exc.msg}")
