"""Show the account behind a phone number, to give it expert access. Needs the account database.

    ../.venv/bin/python scripts/expert_id.py 9876543210
"""

import sys
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.data.user_store import DatabaseUnavailable, get_user  # noqa: E402

if len(sys.argv) != 2:
    sys.exit("Give the expert's phone number")
try:
    user = get_user(sys.argv[1])
except DatabaseUnavailable:
    sys.exit("The account database is not available. Restore Supabase first.")
if not user:
    sys.exit("No account has this number. The expert must sign up first.")
print(f"Name: {user['name']}\nEmail: {user['email'] or 'none'}\nSigned up: {datetime.fromtimestamp(int(user['created_at'])):%d %b %Y %H:%M}")
print("\nAsk the expert whether this is their account: sign-up does not prove who owns the number.")
print(f"If it is, put this in backend/.env and restart the app:\nEXPERT_USER_IDS={user['user_id']}")
