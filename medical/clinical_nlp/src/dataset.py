"""Dataset Ingestion, Document-Level Splitting & Subword BIO Label Alignment.

Supports:
1. Public biomedical NER datasets from Hugging Face: `tner/bc5cdr` and `ncbi/ncbi_disease`
2. Curated Indian + Synthetic Clinical Notes JSONL (`data/annotations/indian_clinical_sample.jsonl`)
3. Subword-to-BIO alignment (`-100` for special tokens and continuation subwords)
"""

import json
from pathlib import Path
import yaml
import torch
from torch.utils.data import Dataset

ROOT = Path(__file__).resolve().parent.parent
CONFIGS_DIR = ROOT / "configs"
DATA_DIR = ROOT / "data"


def load_ner_config() -> dict:
    with open(CONFIGS_DIR / "ner_config.yaml", "r") as f:
        return yaml.safe_load(f)


def align_labels_with_tokens(word_ids: list, word_labels: list[int]) -> list[int]:
    """Align word-level BIO tag IDs to WordPiece subword tokens.

    First subword of each word gets the word's label ID; special tokens (None)
    and continuation subwords get -100 (ignored by CrossEntropyLoss).
    """
    aligned = []
    prev_word_idx = None
    for word_idx in word_ids:
        if word_idx is None:
            aligned.append(-100)
        elif word_idx != prev_word_idx:
            aligned.append(int(word_labels[word_idx]))
        else:
            aligned.append(-100)
        prev_word_idx = word_idx
    return aligned


def create_indian_clinical_annotations(out_path: Path) -> Path:
    """Create a curated, synthetic Indian clinical note dataset with BIO tags."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    # Each record has doc_id (for strict document-level split), tokens, and BIO tags
    samples = [
        {
            "doc_id": "ind_doc_001",
            "tokens": ["Patient", "has", "type", "2", "diabetes", "mellitus", "and", "takes", "Glycomet", "500", "mg", "BD", "."],
            "tags": ["O", "O", "B-DISEASE", "I-DISEASE", "I-DISEASE", "I-DISEASE", "O", "O", "B-MEDICATION", "B-DOSAGE", "I-DOSAGE", "B-FREQUENCY", "O"],
        },
        {
            "doc_id": "ind_doc_001",
            "tokens": ["No", "history", "of", "hypertension", "or", "chest", "pain", "."],
            "tags": ["O", "O", "O", "B-DISEASE", "O", "B-SYMPTOM", "I-SYMPTOM", "O"],
        },
        {
            "doc_id": "ind_doc_002",
            "tokens": ["Admitted", "with", "high", "fever", "and", "suspected", "dengue", ",", "started", "Dolo", "650", "mg", "TDS", "."],
            "tags": ["O", "O", "B-SYMPTOM", "I-SYMPTOM", "O", "O", "B-DISEASE", "O", "O", "B-MEDICATION", "B-DOSAGE", "I-DOSAGE", "B-FREQUENCY", "O"],
        },
        {
            "doc_id": "ind_doc_003",
            "tokens": ["Prescribed", "Augmentin", "625", "mg", "BD", "for", "acute", "bronchitis", "and", "productive", "cough", "."],
            "tags": ["O", "B-MEDICATION", "B-DOSAGE", "I-DOSAGE", "B-FREQUENCY", "O", "B-DISEASE", "I-DISEASE", "O", "B-SYMPTOM", "I-SYMPTOM", "O"],
        },
        {
            "doc_id": "ind_doc_004",
            "tokens": ["History", "of", "asthma", ",", "denies", "shortness", "of", "breath", ",", "uses", "Asthalin", "inhaler", "SOS", "."],
            "tags": ["O", "O", "B-DISEASE", "O", "O", "B-SYMPTOM", "I-SYMPTOM", "I-SYMPTOM", "O", "O", "B-MEDICATION", "I-MEDICATION", "B-FREQUENCY", "O"],
        },
        {
            "doc_id": "ind_doc_005",
            "tokens": ["Patient", "takes", "Azithral", "500", "mg", "OD", "and", "Allegra", "120", "mg", "HS", "for", "allergic", "rhinitis", "."],
            "tags": ["O", "O", "B-MEDICATION", "B-DOSAGE", "I-DOSAGE", "B-FREQUENCY", "O", "B-MEDICATION", "B-DOSAGE", "I-DOSAGE", "B-FREQUENCY", "O", "B-DISEASE", "I-DISEASE", "O"],
        },
        {
            "doc_id": "ind_doc_006",
            "tokens": ["Complains", "of", "severe", "headache", "and", "nausea", ",", "ruled", "out", "malaria", "."],
            "tags": ["O", "O", "B-SYMPTOM", "I-SYMPTOM", "O", "B-SYMPTOM", "O", "O", "O", "B-DISEASE", "O"],
        },
        {
            "doc_id": "ind_doc_007",
            "tokens": ["Started", "Telma", "40", "mg", "OD", "and", "Ecosprin", "75", "mg", "OD", "for", "hypertension", "."],
            "tags": ["O", "B-MEDICATION", "B-DOSAGE", "I-DOSAGE", "B-FREQUENCY", "O", "B-MEDICATION", "B-DOSAGE", "I-DOSAGE", "B-FREQUENCY", "O", "B-DISEASE", "O"],
        },
        {
            "doc_id": "ind_doc_008",
            "tokens": ["Possible", "typhoid", "fever", "with", "abdominal", "pain", ",", "given", "Monocef", "1", "g", "BD", "."],
            "tags": ["O", "B-DISEASE", "I-DISEASE", "O", "B-SYMPTOM", "I-SYMPTOM", "O", "O", "B-MEDICATION", "B-DOSAGE", "I-DOSAGE", "B-FREQUENCY", "O"],
        },
        {
            "doc_id": "ind_doc_009",
            "tokens": ["No", "fever", "today", ",", "continuing", "Pan", "40", "mg", "OD", "before", "breakfast", "."],
            "tags": ["O", "B-SYMPTOM", "O", "O", "O", "B-MEDICATION", "B-DOSAGE", "I-DOSAGE", "B-FREQUENCY", "O", "O", "O"],
        },
        {
            "doc_id": "ind_doc_010",
            "tokens": ["Diagnosed", "with", "osteoarthritis", "and", "joint", "pain", ",", "advised", "Zerodol", "100", "mg", "BD", "."],
            "tags": ["O", "O", "B-DISEASE", "O", "B-SYMPTOM", "I-SYMPTOM", "O", "O", "B-MEDICATION", "B-DOSAGE", "I-DOSAGE", "B-FREQUENCY", "O"],
        },
    ]
    with open(out_path, "w") as f:
        for row in samples:
            f.write(json.dumps(row) + "\n")
    return out_path


class ClinicalNERDataset(Dataset):
    def __init__(self, records: list[dict], tokenizer, label2id: dict[str, int], max_length: int = 256):
        self.encodings = []
        for rec in records:
            tokens = rec["tokens"]
            word_label_ids = [label2id.get(t, 0) for t in rec["tags"]]
            enc = tokenizer(
                tokens,
                is_split_into_words=True,
                truncation=True,
                max_length=max_length,
                padding="max_length",
            )
            aligned = align_labels_with_tokens(enc.word_ids(), word_label_ids)
            enc["labels"] = aligned
            self.encodings.append(enc)

    def __len__(self) -> int:
        return len(self.encodings)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        item = self.encodings[idx]
        return {k: torch.tensor(v, dtype=torch.long) for k, v in item.items()}


def load_bc5cdr_records(split: str = "train", limit: int | None = None) -> list[dict]:
    """Load saved BC5CDR dataset from disk (auto-downloading Parquet if missing)."""
    from datasets import load_dataset, load_from_disk

    cfg = load_ner_config()
    raw_map = cfg["dataset_label_maps"]["bc5cdr"]
    path = DATA_DIR / "raw" / "bc5cdr"
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        load_dataset("tner/bc5cdr", revision="refs/convert/parquet").save_to_disk(str(path))
    ds = load_from_disk(str(path))[split]
    records = []
    for i, row in enumerate(ds):
        if limit is not None and i >= limit:
            break
        tags = [raw_map.get(int(t), "O") for t in row["tags"]]
        records.append({"doc_id": f"bc5cdr_{split}_{i}", "tokens": row["tokens"], "tags": tags})
    return records


def load_ncbi_records(split: str = "train", limit: int | None = None) -> list[dict]:
    """Load saved NCBI Disease dataset from disk (auto-downloading Parquet if missing)."""
    from datasets import load_dataset, load_from_disk

    cfg = load_ner_config()
    raw_map = cfg["dataset_label_maps"]["ncbi_disease"]
    path = DATA_DIR / "raw" / "ncbi_disease"
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        load_dataset("ncbi/ncbi_disease", revision="refs/convert/parquet").save_to_disk(str(path))
    ds = load_from_disk(str(path))[split]
    records = []
    for i, row in enumerate(ds):
        if limit is not None and i >= limit:
            break
        tags = [raw_map.get(int(t), "O") for t in row["ner_tags"]]
        records.append({"doc_id": f"ncbi_{split}_{i}", "tokens": row["tokens"], "tags": tags})
    return records


def load_maccrobat_records(split: str = "train", limit: int | None = None, chunk_words: int = 160) -> list[dict]:
    """Load ktgiahieu/maccrobat2018_2020 with strict document-level 70/15/15 split."""
    from datasets import load_dataset, load_from_disk

    tag_map = {
        "B-Disease_disorder": "B-DISEASE",
        "I-Disease_disorder": "I-DISEASE",
        "B-Sign_symptom": "B-SYMPTOM",
        "I-Sign_symptom": "I-SYMPTOM",
        "B-Medication": "B-MEDICATION",
        "I-Medication": "I-MEDICATION",
        "B-Dosage": "B-DOSAGE",
        "I-Dosage": "I-DOSAGE",
        "B-Frequency": "B-FREQUENCY",
        "I-Frequency": "I-FREQUENCY",
    }
    path = DATA_DIR / "raw" / "maccrobat"
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        load_dataset("ktgiahieu/maccrobat2018_2020").save_to_disk(str(path))
    ds = load_from_disk(str(path))["train"]

    n = len(ds)
    tr_end = int(0.70 * n)
    va_end = int(0.85 * n)
    if split == "train":
        indices = range(0, tr_end)
    elif split == "validation":
        indices = range(tr_end, va_end)
    else:
        indices = range(va_end, n)

    records = []
    for doc_idx in indices:
        row = ds[doc_idx]
        tokens = row["tokens"]
        tags = [tag_map.get(t, "O") for t in row["tags"]]
        for start in range(0, len(tokens), chunk_words):
            end = start + chunk_words
            records.append({
                "doc_id": f"maccrobat_doc_{doc_idx}",
                "tokens": tokens[start:end],
                "tags": tags[start:end],
            })
            if limit is not None and len(records) >= limit:
                return records
    return records


def load_indian_records() -> list[dict]:
    path = DATA_DIR / "annotations" / "indian_clinical_sample.jsonl"
    if not path.exists():
        create_indian_clinical_annotations(path)
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def verify_zero_doc_overlap(train_recs: list[dict], val_recs: list[dict], test_recs: list[dict]) -> None:
    tr_ids = {r["doc_id"] for r in train_recs}
    va_ids = {r["doc_id"] for r in val_recs}
    te_ids = {r["doc_id"] for r in test_recs}
    assert tr_ids.isdisjoint(va_ids), "Data leakage: doc_id overlap between train and val!"
    assert tr_ids.isdisjoint(te_ids), "Data leakage: doc_id overlap between train and test!"
    assert va_ids.isdisjoint(te_ids), "Data leakage: doc_id overlap between val and test!"
