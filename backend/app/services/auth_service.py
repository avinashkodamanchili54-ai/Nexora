"""
JWT auth utilities — sign / verify tokens.
SECRET_KEY comes from JWT_SECRET in .env. It is never written in the code: anyone who knows it can
sign in as any farmer.
"""
import logging
import os
import secrets
from datetime import datetime, timedelta, timezone
from typing import Optional

import app.config  # noqa: F401  loads .env first

SECRET_KEY = os.getenv("JWT_SECRET", "").strip()
if len(SECRET_KEY) < 32:
    logging.getLogger("auth").warning("JWT_SECRET is missing or short. Using a temporary key: everyone is signed out at each restart.")
    SECRET_KEY = secrets.token_hex(32)
ALGORITHM = "HS256"
ACCESS_TOKEN_EXPIRE_MINUTES = 60 * 24 * 7  # 7 days


def create_access_token(data: dict) -> str:
    try:
        from jose import jwt  # type: ignore
    except ImportError:
        raise RuntimeError("python-jose not installed. Run: pip install python-jose[cryptography]")

    payload = data.copy()
    payload["exp"] = datetime.now(timezone.utc) + timedelta(minutes=ACCESS_TOKEN_EXPIRE_MINUTES)
    return jwt.encode(payload, SECRET_KEY, algorithm=ALGORITHM)


def decode_token(token: str) -> Optional[dict]:
    try:
        from jose import jwt, JWTError  # type: ignore
        return jwt.decode(token, SECRET_KEY, algorithms=[ALGORITHM])
    except Exception:
        return None

