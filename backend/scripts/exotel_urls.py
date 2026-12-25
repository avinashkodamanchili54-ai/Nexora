"""Print the private addresses to paste into the Exotel call flow. Do not share them.

    ../.venv/bin/python scripts/exotel_urls.py https://your-tunnel-address
"""

import sys
from pathlib import Path

from dotenv import load_dotenv

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
load_dotenv(Path(__file__).resolve().parent.parent / ".env")

from app.routers.exotel_phone import path_secret  # noqa: E402

if len(sys.argv) != 2 or not sys.argv[1].startswith("https://"):
    sys.exit("Give the tunnel address, like https://some-words.trycloudflare.com")
if not path_secret():
    sys.exit("PHONE_TOOL_SECRET is missing in backend/.env")
for name in ("say", "key", "heard", "wait", "ready"):
    print(f"{name:6} {sys.argv[1].rstrip('/')}/exotel/{path_secret()}/{name}")
print(f"\nVoicebot step (live audio, use this if Exotel allows it):\n{sys.argv[1].rstrip('/').replace('https://', 'wss://')}/exotel/{path_secret()}/stream")
