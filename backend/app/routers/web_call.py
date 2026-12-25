"""A private web link that lets someone talk to Krishi Sakhi from a phone browser. No phone company.

The link is signed and stops working by itself. Limits protect the Sarvam credit if a link is passed on.
"""

import asyncio
import hashlib
import hmac
import os
import secrets
import time
from pathlib import Path
from typing import Dict

from fastapi import APIRouter, HTTPException, WebSocket
from fastapi.responses import HTMLResponse

from app.routers.vobiz_phone import Call, public_url, run

router = APIRouter(prefix="/call", tags=["Web call"])

PAGE = (Path(__file__).with_name("web_call.html")).read_text(encoding="utf-8")
CALL_SECONDS = 300
CALLS_PER_LINK = 10
MAX_MESSAGE = 20_000
used: Dict[str, int] = {}
live: set = set()


def _signature(expires: str) -> str:
    secret = os.getenv("PHONE_TOOL_SECRET", "").strip()
    if len(secret) < 32:
        return ""
    return hmac.new(secret.encode(), f"web-call:{expires}".encode(), hashlib.sha256).hexdigest()


def make_link(minutes: int) -> str:
    expires = str(int(time.time()) + minutes * 60)
    signature = _signature(expires)
    if not signature:
        raise ValueError("PHONE_TOOL_SECRET must have at least 32 characters.")
    return f"{expires}-{signature}"


def valid(link: str) -> bool:
    expires, _, signature = link.partition("-")
    good = _signature(expires)
    return bool(good) and hmac.compare_digest(good.encode(), signature.encode()) and int(expires) > time.time()


class WebCall(Call):
    """The same call, but the page also shows what is happening."""

    async def reply_to(self, sound: bytes) -> None:
        await self.send("thinking")
        await super().reply_to(sound)

    async def say(self, text: str, answer: bool = False) -> None:
        await self.send("caption", text=text)
        await super().say(text, answer)

    def hear(self, payload: str) -> None:
        if len(payload) <= MAX_MESSAGE:
            super().hear(payload)


@router.get("/{link}", response_class=HTMLResponse)
async def page(link: str):
    if not valid(link):
        raise HTTPException(status_code=404, detail="This link has ended. Ask for a new one.")
    nonce = secrets.token_urlsafe(16)
    socket = public_url().replace("https://", "wss://")
    return HTMLResponse(PAGE.replace("NONCE", nonce), headers={
        "Content-Security-Policy": f"default-src 'none'; script-src 'nonce-{nonce}' blob:; worker-src blob:; "
        f"style-src 'nonce-{nonce}'; connect-src 'self' {socket}; base-uri 'none'; form-action 'none'; frame-ancestors 'none'",
        "Permissions-Policy": "microphone=(self), camera=(), geolocation=()",
        "Referrer-Policy": "no-referrer", "Cache-Control": "no-store", "X-Robots-Tag": "noindex",
        "X-Content-Type-Options": "nosniff",
    })


@router.websocket("/{link}/stream")
async def stream(socket: WebSocket, link: str):
    if not valid(link):
        await socket.close(code=1008)
        return
    await socket.accept()
    if live or used.get(link, 0) >= CALLS_PER_LINK:
        await socket.send_json({"event": "busy" if live else "used_up"})
        await socket.close()
        return
    call = WebCall(socket)
    call.id = f"web-{secrets.token_hex(16)}"  # ours, never the visitor's
    used[link] = used.get(link, 0) + 1
    live.add(call)
    try:
        async with asyncio.timeout(CALL_SECONDS):
            await run(call)
    except TimeoutError:
        try:
            await socket.send_json({"event": "stop"})
            await socket.close()
        except RuntimeError:
            pass  # already gone
    finally:
        live.discard(call)
