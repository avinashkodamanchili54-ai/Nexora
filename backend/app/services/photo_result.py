"""When a stored leaf photo result counts as sure. One rule for alerts, for the agents and for phone calls."""

from app.config import LOW_CONFIDENCE_THRESHOLD, OTHER_CROPS_SURE, V4_NEVER_SURE, V4_SURE


def is_healthy(scan: dict) -> bool:
    return scan["disease_id"] == "normal" or "healthy" in f"{scan['disease_id']} {scan['disease_name']}".lower()


def confident(confidence: float, model_mode: str) -> bool:
    """Each model has its own limit. A stored scan keeps the limit of the model that made it."""
    mode = (model_mode or "").lower()
    if "krishi-sakhi-v4" in mode:
        crop = mode.rpartition("|")[2]   # the crop the farmer chose: "[P(Disease | Potato)]"
        return confidence >= V4_SURE and not any(name in crop for name in V4_NEVER_SURE)
    if "plantvillage" in mode or "plantdoc" in mode:
        return confidence >= OTHER_CROPS_SURE
    return confidence >= LOW_CONFIDENCE_THRESHOLD


def is_sure(scan: dict) -> bool:
    if scan.get("verdict") == "disagrees":   # what the farmer saw does not fit the photo
        return False
    poor = scan.get("quality_score") is not None and scan["quality_score"] < 45   # image_quality_service calls this unusable
    return not poor and confident(scan["confidence"], scan.get("model_mode"))
