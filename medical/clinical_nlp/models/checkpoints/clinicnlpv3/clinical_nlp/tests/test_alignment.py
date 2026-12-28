"""Unit tests for subword BIO label alignment and document-level zero-leakage splits."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from dataset import align_labels_with_tokens, verify_zero_doc_overlap
from preprocessing import split_sentences_with_sections


def test_align_labels_with_tokens():
    # Simulated WordPiece output: [CLS], met, ##form, ##in, 500, mg, [SEP], [PAD]
    word_ids = [None, 0, 0, 0, 1, 2, None, None]
    word_labels = [5, 7, 8]  # B-MEDICATION, B-DOSAGE, I-DOSAGE
    aligned = align_labels_with_tokens(word_ids, word_labels)
    assert aligned == [-100, 5, -100, -100, 7, 8, -100, -100]


def test_zero_doc_overlap():
    tr = [{"doc_id": "d1"}, {"doc_id": "d2"}]
    va = [{"doc_id": "d3"}]
    te = [{"doc_id": "d4"}]
    verify_zero_doc_overlap(tr, va, te)


def test_section_and_sentence_splitting():
    note = "Diagnosis:\nType 2 diabetes mellitus.\nMedications:\nMetformin 500 mg BD."
    spans = split_sentences_with_sections(note)
    assert len(spans) == 2
    assert spans[0].section == "diagnosis"
    assert spans[1].section == "medications"
    assert note[spans[1].start_char:spans[1].end_char] == "Metformin 500 mg BD."
