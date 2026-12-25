"""One Sarvam chat call, to check the key works. Run: ../.venv/bin/python scripts/sarvam_hello.py"""
import os
import sys
from pathlib import Path

from dotenv import load_dotenv
from sarvamai import SarvamAI

load_dotenv(Path(__file__).resolve().parent.parent / ".env")
if not os.getenv("SARVAM_API_KEY", "").strip():
    sys.exit("SARVAM_API_KEY is empty. Paste your key into backend/.env first.")

response = SarvamAI(api_subscription_key=os.environ["SARVAM_API_KEY"].strip()).chat.completions(
    model="sarvam-105b-conversations",
    messages=[{"role": "user", "content": "Say hello to a farmer in Telugu, in one short sentence."}],
    max_tokens=100,
)
print(response.choices[0].message.content)
