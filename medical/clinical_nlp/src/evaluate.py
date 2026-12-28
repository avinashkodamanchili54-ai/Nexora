"""Entity-level seqeval Evaluation (Precision, Recall, F1, Per-Category F1)."""

import numpy as np
from seqeval.metrics import classification_report, f1_score, precision_score, recall_score


def compute_ner_metrics(
    logits: np.ndarray,
    labels: np.ndarray,
    id2label: dict[int, str],
) -> dict:
    preds = np.argmax(logits, axis=-1)
    true_seqs, pred_seqs = [], []

    for pred_row, label_row in zip(preds, labels):
        t_seq, p_seq = [], []
        for p_id, l_id in zip(pred_row, label_row):
            if int(l_id) == -100:
                continue
            t_seq.append(id2label[int(l_id)])
            p_seq.append(id2label[int(p_id)])
        true_seqs.append(t_seq)
        pred_seqs.append(p_seq)

    non_o_preds = sum(1 for seq in pred_seqs for tag in seq if tag != "O")
    report = classification_report(true_seqs, pred_seqs, output_dict=True, zero_division=0)
    return {
        "precision": round(float(precision_score(true_seqs, pred_seqs, zero_division=0)), 4),
        "recall": round(float(recall_score(true_seqs, pred_seqs, zero_division=0)), 4),
        "entity_f1": round(float(f1_score(true_seqs, pred_seqs, zero_division=0)), 4),
        "non_o_pred_tokens": non_o_preds,
        "per_class": {
            k: {m: round(float(val), 4) for m, val in v.items()}
            for k, v in report.items()
            if k not in ("micro avg", "macro avg", "weighted avg")
        },
    }
