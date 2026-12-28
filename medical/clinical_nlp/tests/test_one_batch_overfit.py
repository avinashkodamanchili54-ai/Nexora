"""Mandatory ml-debugging sanity test: Bio_ClinicalBERT must overfit 1 small batch."""

import sys
from pathlib import Path
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from seed_utils import seed_everything, get_device
from dataset import ClinicalNERDataset, load_indian_records, load_ner_config
from model import build_tokenizer_and_model


def test_one_batch_overfit():
    seed_everything(42)
    device = get_device()
    cfg = load_ner_config()
    labels = cfg["labels"]
    recs = load_indian_records()[:4]
    tokenizer, model, label2id, _ = build_tokenizer_and_model("emilyalsentzer/Bio_ClinicalBERT", labels)
    model.to(device)
    ds = ClinicalNERDataset(recs, tokenizer, label2id, max_length=64)
    batch = {k: torch.stack([ds[i][k] for i in range(len(ds))]).to(device) for k in ds[0].keys()}

    opt = torch.optim.AdamW(model.parameters(), lr=5e-4)
    model.train()
    initial_loss = None
    final_loss = None
    for step in range(35):
        opt.zero_grad(set_to_none=True)
        out = model(**batch)
        loss = out.loss
        if initial_loss is None:
            initial_loss = float(loss.item())
        loss.backward()
        opt.step()
        final_loss = float(loss.item())

    assert initial_loss is not None and final_loss < 0.25 and final_loss < initial_loss * 0.2, (
        f"Failed 1-batch overfit sanity check: initial={initial_loss:.4f}, final={final_loss:.4f}"
    )
