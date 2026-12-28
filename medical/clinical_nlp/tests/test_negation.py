"""Unit tests for Clinical Negation, Medication Relation Linking, and D3 Normalization."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from negation import detect_assertion
from relations import link_medication_relations
from terminology import IndianTerminologyMapper


def test_negation_and_assertions():
    s1 = "Patient has no history of diabetes mellitus."
    assert detect_assertion(s1, s1.index("diabetes")) == "absent"

    s2 = "Admitted with possible dengue fever."
    assert detect_assertion(s2, s2.index("dengue")) == "uncertain"

    s3 = "History of asthma since childhood."
    assert detect_assertion(s3, s3.index("asthma")) == "historical"

    s4 = "Patient has type 2 diabetes mellitus."
    assert detect_assertion(s4, s4.index("diabetes")) == "present"


def test_medication_relation_linking():
    entities = [
        {"label": "MEDICATION", "text": "Augmentin", "start_char": 11, "end_char": 20, "confidence": 0.94, "status": "present"},
        {"label": "DOSAGE", "text": "625 mg", "start_char": 21, "end_char": 27, "confidence": 0.91, "status": "present"},
        {"label": "FREQUENCY", "text": "BD", "start_char": 28, "end_char": 30, "confidence": 0.89, "status": "present"},
    ]
    meds = link_medication_relations(entities)
    assert len(meds) == 1
    assert meds[0]["name"] == "Augmentin"
    assert meds[0]["dosage"] == "625 mg"
    assert meds[0]["frequency"] == "BD"


def test_indian_d3_normalization():
    mapper = IndianTerminologyMapper()
    salt, count = mapper.normalize_medication("Augmentin")
    if mapper.brand_to_salt:
        assert salt is not None and "Amoxycillin" in salt
        assert count is None or count > 0
