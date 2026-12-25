"""A small separate server for phone calls. Only this one goes on the internet.

The main app must not: it has login, history and database routes. From the backend folder:
    ../.venv/bin/python -m uvicorn app.phone_main:app --port 8100
"""

import logging
import threading
from contextlib import asynccontextmanager

from fastapi import FastAPI

from app.routers import exotel_live, exotel_phone, phone, twilio_phone, vobiz_phone, web_call
from app.services import call_tools


# Times and outcomes of each call, never the farmer's words or number. Only our own log: others would print web addresses.
_lines = logging.StreamHandler()
_lines.setFormatter(logging.Formatter("%(asctime)s CALL %(message)s", "%H:%M:%S"))
logging.getLogger("call_agent").addHandler(_lines)
logging.getLogger("call_agent").setLevel(logging.INFO)

_guide_ready = threading.Event()


def _warm_up() -> None:
    call_tools.warm_up()
    _guide_ready.set()


@asynccontextmanager
async def _lifespan(_app: FastAPI):
    # In the background, so the server answers at once and the first caller does not wait for the model.
    threading.Thread(target=_warm_up, daemon=True).start()
    yield


app = FastAPI(lifespan=_lifespan, title="Krishi Sakhi phone", docs_url=None, redoc_url=None, openapi_url=None)
app.include_router(phone.router)
app.include_router(twilio_phone.router)
app.include_router(vobiz_phone.router)
app.include_router(web_call.router)
app.include_router(exotel_phone.router)
app.include_router(exotel_live.router)


@app.get("/health")
def health():
    """guide_ready is false for the first seconds: wait for it before taking calls."""
    return {"ok": True, "guide_ready": _guide_ready.is_set()}
