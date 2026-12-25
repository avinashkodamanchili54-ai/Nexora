"""Put the Supabase database address in backend/.env. The password is typed here, hidden, and never shown.

    .venv/bin/python backend/scripts/set_database.py
"""

import getpass
import re
import sys
from pathlib import Path
from urllib.parse import quote

import psycopg2

ENV = Path(__file__).resolve().parent.parent / ".env"

address = (sys.argv[1] if len(sys.argv) > 1 else input("Paste the Session pooler address from Supabase (Connect > Session pooler):\n> ")).strip().strip("\"'")
found = re.match(r"postgres(?:ql)?://(postgres\.[a-z0-9]+):.*@(aws-\d-[a-z0-9-]+\.pooler\.supabase\.com):(\d+)/(\w+)", address)
if not found:
    sys.exit("This is not a Session pooler address. It starts with postgresql://postgres. and contains pooler.supabase.com")
user, host, port, name = found.groups()
print(f"Project: {user.removeprefix('postgres.')}")
password = getpass.getpass("Database password (nothing appears while you type): ")
if not password:
    sys.exit("No password typed. Nothing was changed.")
url = f"postgresql://{user}:{quote(password, safe='')}@{host}:{port}/{name}?sslmode=require"
try:
    psycopg2.connect(url, connect_timeout=10).close()
except psycopg2.Error as exc:
    reason = "The password is wrong." if "password" in str(exc) else "The address was refused. Copy it again from Supabase."
    sys.exit(f"Could not connect. {reason} Nothing was changed.")
lines = [line for line in ENV.read_text(encoding="utf-8").splitlines() if not line.startswith("SUPABASE_DB_URL=")]
ENV.write_text("\n".join([*lines, f"SUPABASE_DB_URL={url}"]) + "\n", encoding="utf-8")
print("Connected. The new address is saved in backend/.env.")
