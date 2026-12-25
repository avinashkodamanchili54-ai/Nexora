import asyncio

from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile
from fastapi.responses import Response

from app.config import SUPPORTED_LANGUAGES
from app.models.schemas import TTSRequest, VoiceSTTResponse
from app.routers.auth import _get_current_user
from app.services.llm_service import llm_service
from app.services.voice_service import voice_service

router = APIRouter(prefix="/api/voice", tags=["Multilingual Voice Agent"])


@router.post("/tts")
async def text_to_speech(payload: TTSRequest):
    if payload.language not in SUPPORTED_LANGUAGES:
        raise HTTPException(
            status_code=422,
            detail=f"Unsupported language '{payload.language}'. Choose from {list(SUPPORTED_LANGUAGES)}.",
        )
    if not payload.text.strip():
        raise HTTPException(status_code=422, detail="Text is required for speech synthesis.")
    try:
        audio_bytes = await voice_service.synthesize(payload.text, payload.language)
        if not audio_bytes:
            raise HTTPException(status_code=503, detail="No audio generated.")
        return Response(content=audio_bytes, media_type="audio/mpeg")
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=503, detail=f"Voice synthesis unavailable: {exc}") from exc


MAX_AUDIO_BYTES = 3_000_000   # far more than the 15 seconds the app records


@router.post("/stt", response_model=VoiceSTTResponse, dependencies=[Depends(_get_current_user)])
async def speech_to_text(
    audio: UploadFile = File(...),
    language: str = Form("te"),
):
    if language not in SUPPORTED_LANGUAGES:
        raise HTTPException(status_code=422, detail=f"Unsupported language '{language}'.")
    audio_bytes = await audio.read(MAX_AUDIO_BYTES + 1)
    if len(audio_bytes) > MAX_AUDIO_BYTES:
        raise HTTPException(status_code=413, detail="The recording is too long.")
    if not audio_bytes:
        raise HTTPException(status_code=400, detail="Audio file is empty.")
    mime = audio.content_type or "audio/webm"
    transcript = await asyncio.to_thread(llm_service.transcribe_audio, audio_bytes, mime, language)
    if not transcript:
        raise HTTPException(status_code=503, detail="Transcription unavailable.")
    return VoiceSTTResponse(transcript=transcript, language=language)
