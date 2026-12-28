"""FastAPI Service for Structured Clinical NLP Extraction (/extract)."""

import os
from pathlib import Path
import sys
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from inference import ClinicalDocumentResult, ClinicalNLPPipeline

app = FastAPI(title="Clinical NLP Extraction Service", version="1.0.0")
_pipeline: ClinicalNLPPipeline | None = None


class ExtractRequest(BaseModel):
    text: str = Field(min_length=3, max_length=20000)
    confidence_threshold: float = Field(default=0.80, ge=0.0, le=1.0)


def get_pipeline() -> ClinicalNLPPipeline:
    global _pipeline
    if _pipeline is None:
        ckpt = os.environ.get("CLINICAL_NLP_CHECKPOINT")
        if not ckpt:
            ckpts = sorted((ROOT / "models" / "checkpoints").glob("*"))
            if not ckpts:
                raise RuntimeError("No trained checkpoint found in models/checkpoints/")
            ckpt = str(ckpts[0])
        _pipeline = ClinicalNLPPipeline(ckpt)
    return _pipeline


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/extract", response_model=ClinicalDocumentResult)
def extract_clinical_info(req: ExtractRequest):
    try:
        pipe = get_pipeline()
        return pipe.extract(req.text, confidence_threshold=req.confidence_threshold)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc
