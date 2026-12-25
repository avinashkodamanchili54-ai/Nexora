import threading
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from app.data.user_store import DatabaseUnavailable

from app.routers import (
    assistant,
    auth,
    alerts,
    call_agent,
    cases,
    diseases,
    farmers,
    geo,
    history,
    investigate,
    models_info,
    predict,
    voice,
    weather,
    permapeople,
)

from app.services import call_tools


@asynccontextmanager
async def _lifespan(_app: FastAPI):
    # In the background: loading the search model takes about ten seconds, longer than the first question may wait.
    threading.Thread(target=call_tools.warm_up, daemon=True).start()
    yield


app = FastAPI(
    lifespan=_lifespan,
    title="KRISHI SAKHI AI",
    description="Predictive Crop Health & Root-Cause Intelligence Platform",
    version="1.1.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.exception_handler(HTTPException)
async def http_exception_handler(_request: Request, exc: HTTPException):
    code_map = {
        400: "BAD_REQUEST",
        401: "NOT_SIGNED_IN",
        403: "NOT_ALLOWED",
        404: "NOT_FOUND",
        413: "PAYLOAD_TOO_LARGE",
        422: "VALIDATION_ERROR",
        503: "SERVICE_UNAVAILABLE",
    }
    return JSONResponse(
        status_code=exc.status_code,
        content={
            "error": {
                "code": code_map.get(exc.status_code, "HTTP_ERROR"),
                "message": str(exc.detail),
            }
        },
    )


@app.exception_handler(DatabaseUnavailable)
async def database_unavailable_handler(_request: Request, _exc: DatabaseUnavailable):
    message = "The account database is not available right now. Please try again later."
    return JSONResponse(status_code=503, content={"error": {"code": "SERVICE_UNAVAILABLE", "message": message}})


@app.exception_handler(RequestValidationError)
async def validation_exception_handler(_request: Request, exc: RequestValidationError):
    # What was typed is left out: it can hold a password.
    details = [{k: e[k] for k in ("type", "loc", "msg")} for e in exc.errors()]
    ours = [e["msg"].removeprefix("Value error, ") for e in details if e["type"] == "value_error"]
    return JSONResponse(
        status_code=422,
        content={
            "error": {
                "code": "VALIDATION_ERROR",
                "message": ours[0] if ours else "Invalid request payload.",
                "details": details,
            }
        },
    )


app.include_router(auth.router)
app.include_router(alerts.router)
app.include_router(predict.router)
app.include_router(investigate.router)
app.include_router(assistant.router)
app.include_router(call_agent.router)
app.include_router(cases.router)
app.include_router(voice.router)
app.include_router(diseases.router)
app.include_router(weather.router)
app.include_router(farmers.router)
app.include_router(geo.router)
app.include_router(history.router)
app.include_router(models_info.router)
app.include_router(permapeople.router)


@app.get("/health")
def health_check():
    return {"status": "ok", "service": "krishi-sakhi-ai", "version": "1.1.0"}
