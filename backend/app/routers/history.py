from typing import List

from fastapi import APIRouter, Depends, HTTPException

from app.data import scan_store
from app.data.store import DatabaseUnavailable
from app.models.schemas import ExpertVerifyRequest, ScanHistoryEntry
from app.routers.auth import _get_current_user, is_expert

router = APIRouter(prefix="/api/history", tags=["Crop Health History"])


def _entry(row: dict) -> ScanHistoryEntry:
    return ScanHistoryEntry(
        scan_id=row["scan_id"],
        timestamp=row["timestamp"],
        filename=row["filename"],
        crop_mode=row["crop_mode"],
        disease_id=row["disease_id"],
        disease_name=row["disease_name"],
        confidence=row["confidence"],
        severity=row["severity"],
        language=row["language"],
        quality_score=row["quality_score"],
        expert_status=row["expert_status"],
        follow_up_note=row.get("follow_up_note"),
    )


@router.get("", response_model=List[ScanHistoryEntry])
def get_scan_history(user: dict = Depends(_get_current_user)):
    """The signed-in farmer's own scans, newest first.

    Photos the capture gate refused are left out of this list, because there is no diagnosis to
    show for them. They are still stored, and scan_store.refusal_rate() counts them.
    """
    try:
        rows = scan_store.list_scans(user["user_id"], diagnosed_only=True)
    except DatabaseUnavailable as exc:
        raise HTTPException(status_code=503, detail="Scan history is not available right now.") from exc
    return [_entry(r) for r in rows]


@router.patch("/{scan_id}/verify", response_model=ScanHistoryEntry)
def verify_scan_entry(scan_id: str, payload: ExpertVerifyRequest, user: dict = Depends(_get_current_user)):
    if not is_expert(user):
        raise HTTPException(status_code=403, detail="Only an agriculture expert can verify a scan.")
    try:
        row = scan_store.set_expert_status(scan_id, payload.expert_status, payload.follow_up_note)
    except DatabaseUnavailable as exc:
        raise HTTPException(status_code=503, detail="Scan history is not available right now.") from exc
    if not row:
        raise HTTPException(status_code=404, detail="Scan entry not found.")
    return _entry(row)


@router.delete("")
def clear_scan_history(user: dict = Depends(_get_current_user)):
    """Removes only this farmer's scans. Reached from the button, never from the voice agent."""
    try:
        removed = scan_store.clear(user["user_id"])
    except DatabaseUnavailable as exc:
        raise HTTPException(status_code=503, detail="Scan history is not available right now.") from exc
    return {"cleared": True, "removed": removed}
