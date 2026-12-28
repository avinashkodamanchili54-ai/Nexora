"""End-to-End Clinical NLP Inference Pipeline with Pydantic Validation & Evidence Spans."""

from pathlib import Path
import sys
from pydantic import BaseModel, Field
import torch
from transformers import AutoModelForTokenClassification, AutoTokenizer, pipeline

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from preprocessing import clean_clinical_text, split_sentences_with_sections
from negation import detect_assertion
from relations import link_medication_relations
from terminology import IndianTerminologyMapper
from seed_utils import get_device


class ConditionOut(BaseModel):
    name: str
    label: str
    status: str
    confidence: float = Field(ge=0.0, le=1.0)
    section: str
    start_char: int
    end_char: int
    evidence_text: str


class MedicationOut(BaseModel):
    name: str
    dosage: str | None = None
    frequency: str | None = None
    duration: str | None = None
    status: str
    confidence: float = Field(ge=0.0, le=1.0)
    start_char: int
    end_char: int
    normalized_salt: str | None = None
    d3_brand_count: int | None = None


class ClinicalDocumentResult(BaseModel):
    model_used: str
    conditions: list[ConditionOut]
    symptoms: list[ConditionOut]
    medications: list[MedicationOut]
    review_required: bool
    review_reasons: list[str]


class ClinicalNLPPipeline:
    def __init__(self, checkpoint_dir: str | Path):
        self.checkpoint_dir = str(checkpoint_dir)
        device = get_device()
        device_idx = 0 if device.type == "cuda" else (-1 if device.type == "cpu" else device)
        self.tokenizer = AutoTokenizer.from_pretrained(self.checkpoint_dir)
        self.model = AutoModelForTokenClassification.from_pretrained(self.checkpoint_dir)
        self.ner = pipeline(
            "token-classification",
            model=self.model,
            tokenizer=self.tokenizer,
            aggregation_strategy="first",
            device=device_idx,
        )
        self.terminology = IndianTerminologyMapper()

    def extract(self, text: str, confidence_threshold: float = 0.80) -> ClinicalDocumentResult:
        cleaned = clean_clinical_text(text)
        sent_spans = split_sentences_with_sections(cleaned)

        all_entities: list[dict] = []
        conditions: list[ConditionOut] = []
        symptoms: list[ConditionOut] = []
        review_reasons: list[str] = []

        for sent in sent_spans:
            raw_ents = self.ner(sent.text)
            for ent in raw_ents:
                label = str(ent["entity_group"])
                conf = round(float(ent["score"]), 4)
                s_local = int(ent["start"])
                e_local = int(ent["end"])
                s_global = sent.start_char + s_local
                e_global = sent.start_char + e_local
                span_txt = cleaned[s_global:e_global]
                status = detect_assertion(sent.text, s_local, sent.section)

                if conf < confidence_threshold:
                    review_reasons.append(f"Low confidence ({conf:.2f}) for '{span_txt}'")
                if status == "uncertain":
                    review_reasons.append(f"Uncertain assertion for '{span_txt}'")

                rec = {
                    "label": label,
                    "text": span_txt,
                    "status": status,
                    "confidence": conf,
                    "section": sent.section,
                    "start_char": s_global,
                    "end_char": e_global,
                }
                if label == "MEDICATION":
                    salt, cnt = self.terminology.normalize_medication(span_txt)
                    rec["normalized_salt"] = salt
                    rec["d3_brand_count"] = cnt
                all_entities.append(rec)

                if label == "DISEASE":
                    conditions.append(
                        ConditionOut(
                            name=span_txt, label=label, status=status, confidence=conf,
                            section=sent.section, start_char=s_global, end_char=e_global, evidence_text=sent.text,
                        )
                    )
                elif label == "SYMPTOM":
                    symptoms.append(
                        ConditionOut(
                            name=span_txt, label=label, status=status, confidence=conf,
                            section=sent.section, start_char=s_global, end_char=e_global, evidence_text=sent.text,
                        )
                    )

        meds = [MedicationOut(**m) for m in link_medication_relations(all_entities, full_text=cleaned)]
        if not conditions and not symptoms and not meds:
            review_reasons.append("No clinical entities detected")

        return ClinicalDocumentResult(
            model_used=Path(self.checkpoint_dir).name,
            conditions=conditions,
            symptoms=symptoms,
            medications=meds,
            review_required=len(review_reasons) > 0,
            review_reasons=review_reasons,
        )
