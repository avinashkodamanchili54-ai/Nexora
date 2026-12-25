import json
from typing import List
from fastapi import APIRouter, Depends, HTTPException

from app.config import DATA_DIR
from app.models.schemas import ExpertVerifyRequest, ScanHistoryEntry
from app.routers.auth import _get_current_user, is_expert

router = APIRouter(prefix="/api/history", tags=["Crop Health History"])
HISTORY_FILE = DATA_DIR / "scan_history.json"


def _read_history() -> list:
    if not HISTORY_FILE.exists():
        return []
    try:
        return json.loads(HISTORY_FILE.read_text(encoding="utf-8"))
    except Exception:
        return []


def _write_history(items: list) -> None:
    HISTORY_FILE.write_text(json.dumps(items, indent=2), encoding="utf-8")


@router.get("", response_model=List[ScanHistoryEntry])
def get_scan_history(user: dict = Depends(_get_current_user)):
    """The signed-in farmer's own scans. Scans saved before logins were checked have no owner and are not shown."""
    return [ScanHistoryEntry(**item) for item in _read_history() if item.get("user_id") == user["user_id"]]


@router.patch("/{scan_id}/verify", response_model=ScanHistoryEntry)
def verify_scan_entry(scan_id: str, payload: ExpertVerifyRequest, user: dict = Depends(_get_current_user)):
    if not is_expert(user):
        raise HTTPException(status_code=403, detail="Only an agriculture expert can verify a scan.")
    items = _read_history()
    for item in items:
        if item.get("scan_id") == scan_id:
            item["expert_status"] = payload.expert_status
            if payload.follow_up_note is not None:
                item["follow_up_note"] = payload.follow_up_note
            _write_history(items)
            return ScanHistoryEntry(**item)
    raise HTTPException(status_code=404, detail="Scan entry not found.")


@router.delete("")
def clear_scan_history(user: dict = Depends(_get_current_user)):
    """Removes only this farmer's scans."""
    _write_history([item for item in _read_history() if item.get("user_id") != user["user_id"]])
    return {"cleared": True}
