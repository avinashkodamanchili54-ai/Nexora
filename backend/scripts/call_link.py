"""Print a private link for talking to Krishi Sakhi in a phone browser. It ends by itself.

Run from the backend folder, with the phone server and tunnel on:
    ../.venv/bin/python scripts/call_link.py https://your-tunnel-address [minutes]
"""

import sys
from pathlib import Path

from dotenv import load_dotenv

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
load_dotenv(Path(__file__).resolve().parent.parent / ".env")

from app.routers.web_call import make_link  # noqa: E402

if len(sys.argv) not in (2, 3) or not sys.argv[1].startswith(("https://", "http://localhost")):
    sys.exit("Give the tunnel address, like https://some-words.trycloudflare.com")
minutes = int(sys.argv[2]) if len(sys.argv) == 3 else 60
if not 1 <= minutes <= 1440:
    sys.exit("Minutes must be between 1 and 1440.")
print(f"{sys.argv[1].rstrip('/')}/call/{make_link(minutes)}")
