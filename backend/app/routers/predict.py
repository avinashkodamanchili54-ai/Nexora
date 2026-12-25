import json
from typing import Dict, List, Optional
import uuid
from pydantic import BaseModel, Field
from fastapi import APIRouter, BackgroundTasks, Depends, File, Form, HTTPException, UploadFile

from app.config import (
    MAX_UPLOAD_BYTES,
    SUPPORTED_CROP_MODES,
    SUPPORTED_LANGUAGES,
    UPLOAD_DIR,
)
from app.data import field_store, scan_store
from app.data.store import DatabaseUnavailable
from app.models.schemas import PredictionResponse
from app.routers import alerts
from app.routers.auth import _get_current_user
from app.services import evidence_service, farm_context, medicine_answer, one_check
from app.services.image_quality_service import InvalidImageError, image_quality_service
from app.services import leaf_check, photo_result
from app.services.ml_service import ModelUnavailableError, ml_service
from app.services.recommendation_service import recommendation_service
from app.services.rootcause_service import rootcause_service
from app.services.translation_service import translation_service

router = APIRouter(prefix="/api", tags=["Smart Leaf Scanner"])

# English fallbacks only. The frontend translates by `reason`, so a farmer reading
# Telugu never sees these; they are here for API clients and for the logs.
CAPTURE_HINTS = {
    "too_small": (
        "This photo is too small to read. Take the photo again with the camera, "
        "rather than sending a picture saved from the internet."
    ),
    "blurry": (
        "This photo is out of focus. Rest your elbow on your knee, wait until the "
        "leaf looks sharp on the screen, then take the photo."
    ),
    "not_leaf": "This does not look like a crop leaf. Please take a photo of the leaf itself, close enough to fill the screen.",
    "not_crop": (
        "The crop does not fill enough of this photo. Hold the phone about an arm's "
        "length from the plant so the leaf fills the screen, outdoors in daylight, "
        "with other leaves behind it - not on paper, your hand, or against the sky."
    ),
}


@router.post("/predict", response_model=PredictionResponse)
async def predict_crop_disease(
    image: Optional[UploadFile] = File(None),
    images: Optional[List[UploadFile]] = File(None),
    language: str = Form("en"),
    crop_mode: str = Form("paddy"),
    crop_name: str = Form("Paddy (Rice)"),
    growth_stage: str = Form("Vegetative / Tillering"),
    humidity_percent: Optional[int] = Form(None),
    explain: bool = Form(True),  # an extra paragraph from the AI. It takes 5 to 10 seconds, so the app leaves it out
    user: dict = Depends(_get_current_user),
    background: BackgroundTasks = None,
):
    if language not in SUPPORTED_LANGUAGES:
        raise HTTPException(
            status_code=422,
            detail=f"Unsupported language '{language}'. Choose from {list(SUPPORTED_LANGUAGES)}.",
        )
    if crop_mode not in SUPPORTED_CROP_MODES:
        raise HTTPException(
            status_code=422,
            detail=f"Unsupported crop_mode '{crop_mode}'. Choose from {list(SUPPORTED_CROP_MODES)}.",
        )

    uploads: List[UploadFile] = []
    if images:
        uploads.extend(images[:3])
    elif image is not None:
        uploads.append(image)

    if not uploads:
        raise HTTPException(status_code=400, detail="At least one leaf image is required.")

    paddy = ml_service.uses_paddy_model(crop_mode, crop_name)
    evaluated = []
    for up in uploads:
        if not up.content_type or not up.content_type.startswith("image/"):
            raise HTTPException(status_code=400, detail="All uploaded files must be images.")
        raw = await up.read()
        if not raw:
            raise HTTPException(status_code=400, detail="Uploaded image is empty.")
        if len(raw) > MAX_UPLOAD_BYTES:
            raise HTTPException(status_code=413, detail="Image exceeds 10 MB limit.")
        try:
            q = leaf_check.judge(raw, image_quality_service.assess(raw), paddy)
        except InvalidImageError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        evaluated.append((up.filename or "leaf.jpg", raw, q))

    if humidity_percent is not None:
        humidity_percent = max(0, min(100, humidity_percent))

    # Multi-frame SmartScan: pick the highest-quality frame that passes the capture gate.
    # A farmer who sent three shots is not punished for the two that were blurry.
    frame_scores = [x[2].quality_score for x in evaluated]
    passing = [x for x in evaluated if x[2].block_reason is None]
    if not passing:
        # Every frame failed the capture checks, so there is nothing here the model can
        # read. Refusing is the point: a diagnosis from an unreadable photo is a guess.
        closest = max(evaluated, key=lambda x: x[2].quality_score)[2]
        # Count the refusal before answering. The share of photos turned away is the only way to
        # tell whether the capture gate is set right, and a refusal that is not stored is invisible.
        try:
            scan_store.add_scan(
                user_id=user["user_id"], filename=evaluated[0][0], crop_mode=crop_mode,
                crop_name=crop_name, language=language, quality_score=closest.quality_score,
                block_reason=closest.block_reason,
            )
        except DatabaseUnavailable:
            pass   # the farmer still needs the retake instruction, which does not depend on storage
        raise HTTPException(
            status_code=422,
            detail={
                "code": "IMAGE_NOT_DIAGNOSABLE",
                "reason": closest.block_reason,
                "message": CAPTURE_HINTS[closest.block_reason],
                "foliage_ratio": closest.foliage_ratio,
                "resolution": closest.resolution,
            },
        )
    best_name, image_bytes, quality = max(passing, key=lambda x: x[2].quality_score)

    scan_id = str(uuid.uuid4())[:8]
    safe_name = f"{scan_id}_{best_name.replace('/', '_')}"
    (UPLOAD_DIR / safe_name).write_bytes(image_bytes)

    heatmap_data_url = image_quality_service.generate_lesion_heatmap_b64(image_bytes)

    try:
        raw_label, confidence, model_mode = ml_service.predict_disease(
            image_bytes, crop_mode=crop_mode, crop_name=crop_name
        )
    except ModelUnavailableError as exc:
        # 503, not a diagnosis. Nothing below this line runs, so no invented disease reaches
        # the guidance lookup, the scan history, the assistant or the farmer.
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    guidance = recommendation_service.get_guidance(raw_label)
    if guidance is None:
        raise HTTPException(status_code=404, detail="Disease guidance not found.")

    low_confidence = (
        not photo_result.confident(confidence, model_mode)
        or not quality.is_usable
        or not quality.is_leaf_likely
    )
    localized_guidance, speech_summary = translation_service.localize(
        guidance, language, confidence, low_confidence=low_confidence
    )

    investigation = rootcause_service.investigate(
        guidance=localized_guidance,
        confidence=confidence,
        image_quality=quality,
        crop=crop_name,
        growth_stage=growth_stage,
        humidity_percent=humidity_percent,
        language=language,
        explain=explain,
    )

    try:
        top_raw = ml_service.predict_disease_top_k(
            image_bytes, crop_mode=crop_mode, crop_name=crop_name, top_k=3
        )
    except ModelUnavailableError:
        top_raw = []       # unreachable while predict_disease guards the same condition; kept so
                           # a future caller of this endpoint cannot reintroduce a guess
    top_candidates = []
    for raw_c, conf_c in top_raw:
        g_c = recommendation_service.get_guidance(raw_c)
        if g_c:
            top_candidates.append({
                "disease_id": g_c.disease_id,
                "disease_name": g_c.name,
                "confidence": round(conf_c, 4),
                "severity": g_c.severity,
                "summary": g_c.symptoms[0] if g_c.symptoms else g_c.name,
            })

    try:
        scan_store.add_scan(
            user_id=user["user_id"],
            scan_id=scan_id,
            filename=best_name,
            crop_mode=crop_mode,
            crop_name=crop_name,
            disease_id=localized_guidance.disease_id,
            disease_name=localized_guidance.name,
            confidence=confidence,
            severity=localized_guidance.severity,
            language=language,
            model_mode=model_mode,
            quality_score=quality.quality_score,
            top_candidates=[{k: c[k] for k in ("disease_id", "disease_name", "confidence")} for c in top_candidates],
        )
    except DatabaseUnavailable as exc:
        # The diagnosis is real and the farmer should see it, but saying it was saved when it was
        # not would be a lie the farmer acts on later when the scan is missing from their history.
        raise HTTPException(
            status_code=503,
            detail="The diagnosis could not be saved because the database is unreachable. Please try again.",
        ) from exc

    if background is not None:
        background.add_task(one_check.keep_conditions, user["user_id"], scan_id)
        background.add_task(alerts.after_scan, user["user_id"])   # after the answer is sent, so nobody waits for it

    return PredictionResponse(
        scan_id=scan_id,
        disease_id=localized_guidance.disease_id,
        disease_name=localized_guidance.name,
        crop_mode=crop_mode,
        confidence=confidence,
        low_confidence=low_confidence,
        severity=localized_guidance.severity,
        language=language,
        image_quality=quality,
        heatmap_data_url=heatmap_data_url,
        frames_evaluated=len(evaluated),
        frame_scores=frame_scores,
        guidance=localized_guidance,
        investigation=investigation,
        speech_summary=speech_summary,
        model_mode=model_mode,
        top_candidates=top_candidates,
    )


class CheckRequest(BaseModel):
    scan_id: str = Field(max_length=40)
    field_id: str = Field("", max_length=40)
    language: str = "en"
    answers: Dict[str, str] = Field(default_factory=dict, max_length=12)


@router.post("/predict/check")
def check_one_farm(payload: CheckRequest, background: BackgroundTasks, user: dict = Depends(_get_current_user)):
    """One answer for one photo and one farm. The scan is read from the database, so a page cannot send its own result."""
    try:
        found = one_check.run(user["user_id"], payload.scan_id, payload.language, payload.answers, payload.field_id)
    except one_check.NotFound as exc:
        raise HTTPException(status_code=404, detail=f"This {exc} was not found.") from exc
    except DatabaseUnavailable as exc:
        raise HTTPException(status_code=503, detail="The database is not reachable. Please try again.") from exc
    if payload.answers or payload.field_id:
        farm_context.forget(user["user_id"])
        if payload.field_id:
            background.add_task(one_check.keep_conditions, user["user_id"], payload.scan_id)
    return found


@router.get("/predict/evidence")
def scan_evidence(disease_id: str, sure: bool = False, lang: str = "en", crop: str = "", field_id: str = "", user: dict = Depends(_get_current_user)):
    """Weather, usual weather and our documents for a finished scan. Asked for after the diagnosis, so a slow
    weather service never delays it, and it never changes the diagnosis."""
    guidance = recommendation_service.get_guidance(disease_id)
    if guidance is None:
        raise HTTPException(status_code=404, detail="Disease guidance not found.")
    farm = user.get("farm_profile") or {}
    if field_id:   # the farm the photo is from, not the one in the profile
        try:
            field = field_store.get_field(field_id, user["user_id"])
        except DatabaseUnavailable:
            field = None
        if field:
            farm = {"location": one_check.farm_name(field), "center_lat": field.get("center_lat"), "center_lon": field.get("center_lon")}
    found = evidence_service.gather(guidance, farm, sure)
    acres = farm_context.about(user["user_id"]).acres_for(crop or guidance.crop or "") if sure else None
    name = translation_service.localize(guidance, lang, 1.0)[0].name
    return {**found, "acres": acres, "medicine": medicine_answer.for_disease(guidance.disease_id, name, lang, acres, crop_name=crop or guidance.crop or "") if sure else ""}


@router.post("/predict/diagnose-step")
def diagnose_step(payload: dict, user: dict = Depends(_get_current_user)):
    """Two questions about what the farmer sees. The photo result stays: the answers can agree with it or raise a doubt."""
    import psycopg2
    from app.config import SUPABASE_DB_URL

    username = str(user.get("name") or "Farmer").strip()
    crop_name = (payload.get("crop_name") or "Paddy (Rice)").strip()
    candidates = payload.get("top_candidates") or []
    qa_history = payload.get("qa_history") or []

    if not candidates:
        raise HTTPException(status_code=400, detail="top_candidates is required.")

    names = [c.get("disease_name", "Unknown") for c in candidates[:3]]

    # Turn 0 or Turn 1: ask a distinguishing question
    if len(qa_history) == 0:
        q = (
            f"Looking at the top possibilities for {crop_name} ({', '.join(names)}): "
            f"What do the spots look like up close?"
        )
        opts = [
            "Raised orange/rusty powdery pustules on leaf surface",
            "Long gray-green or brown cigar-shaped/water-soaked lesions",
            "Small circular spots with yellow halo or dark rings",
            "Not sure / mixed symptoms",
        ]
        return {"done": False, "question": q, "options": opts}

    if len(qa_history) == 1:
        q = "Where on the plant did these symptoms appear first, and how is the leaf texture?"
        opts = [
            "Lower/older leaves first; powdery or dusty when touched",
            "Upper/younger leaves; wet, sticky, or spreading rapidly",
            "Evenly scattered across leaf; dry/papery edges",
            "Not sure",
        ]
        return {"done": False, "question": q, "options": opts}

    # The answers are matched by a few words, which is far too weak to overrule the photo model.
    # When they point to another of its candidates, that is a reason to ask an expert, not a new diagnosis.
    joined_ans = " ".join(str(item.get("answer", "")).lower() for item in qa_history)
    signs = (
        (("rust", "powdery", "orange"), ("rust",)),
        (("cigar", "water-soaked"), ("blight",)),
        (("circular spots", "halo", "ring"), ("spot", "blast")),
    )
    chosen = candidates[0]
    fits = [
        c for c in candidates[:3]
        if any(any(w in joined_ans for w in said) and any(n in c.get("disease_name", "").lower() for n in names_)
               for said, names_ in signs)
    ]
    answers_agree = None if not fits else chosen in fits
    if answers_agree:
        explanation = f"What you see also fits {chosen.get('disease_name')}, the photo result."
    elif answers_agree is None:
        explanation = f"Your answers do not settle it. The photo result stays {chosen.get('disease_name')}."
    else:
        explanation = (
            f"The photo looks most like {chosen.get('disease_name')}, but what you see fits "
            f"{fits[0].get('disease_name')} better. Please ask an expert before you spray."
        )

    saved = False
    try:
        conn = psycopg2.connect(SUPABASE_DB_URL)
        cur = conn.cursor()
        cur.execute(
            """
            INSERT INTO public.disease_reports
                (username, crop_name, disease_id, disease_name, confidence, top_candidates, qa_transcript)
            VALUES (%s, %s, %s, %s, %s, %s::jsonb, %s::jsonb)
            """,
            (
                username,
                crop_name,
                chosen.get("disease_id", "unknown"),
                chosen.get("disease_name", "Unknown"),
                float(chosen.get("confidence", 0.0)),
                json.dumps(candidates),
                json.dumps(qa_history),
            ),
        )
        conn.commit()
        cur.close()
        conn.close()
        saved = True
    except Exception as exc:
        print(f"[diagnose_step] DB save warning: {type(exc).__name__}")

    return {
        "done": True,
        "decided_disease": chosen,
        "answers_agree": answers_agree,
        "explanation": explanation,
        "saved_to_db": saved,
    }


@router.get("/predict/reports")
def list_disease_reports(limit: int = 10, _user: dict = Depends(_get_current_user)):
    """Return recent confirmed disease reports from Supabase for Risk Radar."""
    import psycopg2
    from psycopg2.extras import RealDictCursor
    from app.config import SUPABASE_DB_URL

    try:
        conn = psycopg2.connect(SUPABASE_DB_URL)
        cur = conn.cursor(cursor_factory=RealDictCursor)
        cur.execute(
            """
            SELECT id, crop_name, disease_id, disease_name, confidence, created_at
            FROM public.disease_reports
            ORDER BY created_at DESC
            LIMIT %s
            """,
            (max(1, min(limit, 50)),),
        )
        rows = cur.fetchall()
        cur.close()
        conn.close()
        for r in rows:
            if r.get("created_at"):
                r["created_at"] = r["created_at"].isoformat()
        return {"reports": rows}
    except Exception as exc:
        print(f"[disease_reports] {type(exc).__name__}")
        return {"reports": [], "error": "Reports are not available right now."}
