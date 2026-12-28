"""Reproducible Bio_ClinicalBERT / BioBERT NER Trainer with MLflow & Failure Guards."""

import argparse
import csv
import json
import time
from pathlib import Path
import sys
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from transformers import get_cosine_schedule_with_warmup, get_linear_schedule_with_warmup
import mlflow
import yaml

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from seed_utils import seed_everything, get_device
from dataset import (
    ClinicalNERDataset,
    load_bc5cdr_records,
    load_maccrobat_records,
    load_ncbi_records,
    load_ner_config,
    verify_zero_doc_overlap,
)
from model import build_tokenizer_and_model
from evaluate import compute_ner_metrics


def load_train_config() -> dict:
    with open(ROOT / "configs" / "training_config.yaml", "r") as f:
        return yaml.safe_load(f)


def eval_loop(model, loader: DataLoader, device: torch.device, id2label: dict[int, str]) -> tuple[float, dict]:
    model.eval()
    total_loss = 0.0
    all_logits, all_labels = [], []
    with torch.no_grad():
        for batch in loader:
            batch = {k: v.to(device) for k, v in batch.items()}
            out = model(**batch)
            total_loss += float(out.loss.item())
            all_logits.append(out.logits.cpu().numpy())
            all_labels.append(batch["labels"].cpu().numpy())
    avg_loss = total_loss / max(len(loader), 1)
    metrics = compute_ner_metrics(np.concatenate(all_logits, axis=0), np.concatenate(all_labels, axis=0), id2label)
    return avg_loss, metrics


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-name", type=str, default=None)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--max-train-samples", type=int, default=None)
    parser.add_argument("--max-eval-samples", type=int, default=None)
    parser.add_argument("--include-ncbi", action="store_true")
    parser.add_argument("--include-maccrobat", action="store_true")
    parser.add_argument("--maccrobat-repeat", type=int, default=1, help="Oversample MACCROBAT train records only (leak-free)")
    parser.add_argument("--class-weighted", action="store_true", help="Use smoothed inverse-freq CrossEntropyLoss weights from train split")
    parser.add_argument("--max-length", type=int, default=None)
    parser.add_argument("--cosine-lr", action="store_true")
    parser.add_argument("--two-stage", action="store_true", help="Stage 1: freeze BERT & train classifier head; Stage 2: unfreeze & fine-tune")
    parser.add_argument("--stage1-epochs", type=int, default=2)
    parser.add_argument("--stage1-lr", type=float, default=1e-3)
    parser.add_argument("--run-name", type=str, default=None)
    args = parser.parse_args()

    t_cfg = load_train_config()
    n_cfg = load_ner_config()

    seed = int(t_cfg["seed"])
    seed_everything(seed)
    device = get_device()

    model_name = args.model_name or t_cfg["primary_model"]
    epochs = args.epochs or int(t_cfg["epochs"])
    batch_size = args.batch_size or int(t_cfg["train_batch_size"])
    eval_bs = int(t_cfg["eval_batch_size"])
    lr = args.lr or float(t_cfg["learning_rate"])
    patience = int(t_cfg["early_stopping_patience"])
    labels = n_cfg["labels"]
    max_len = args.max_length or int(n_cfg["max_length"])

    # Load document-level splits
    tr_recs = load_bc5cdr_records("train", limit=args.max_train_samples)
    va_recs = load_bc5cdr_records("validation", limit=args.max_eval_samples)
    te_recs = load_bc5cdr_records("test", limit=args.max_eval_samples)
    if args.include_ncbi:
        tr_recs += load_ncbi_records("train", limit=args.max_train_samples)
        va_recs += load_ncbi_records("validation", limit=args.max_eval_samples)
        te_recs += load_ncbi_records("test", limit=args.max_eval_samples)
    if args.include_maccrobat:
        mac_tr = load_maccrobat_records("train", limit=args.max_train_samples)
        tr_recs += mac_tr * max(1, args.maccrobat_repeat)
        va_recs += load_maccrobat_records("validation", limit=args.max_eval_samples)
        te_recs += load_maccrobat_records("test", limit=args.max_eval_samples)

    verify_zero_doc_overlap(tr_recs, va_recs, te_recs)

    tokenizer, model, label2id, id2label = build_tokenizer_and_model(model_name, labels)
    model.to(device)

    tr_ds = ClinicalNERDataset(tr_recs, tokenizer, label2id, max_length=max_len)
    va_ds = ClinicalNERDataset(va_recs, tokenizer, label2id, max_length=max_len)
    te_ds = ClinicalNERDataset(te_recs, tokenizer, label2id, max_length=max_len)

    loss_fn = None
    if args.class_weighted:
        counts = np.zeros(len(labels), dtype=np.float64)
        for enc in tr_ds.encodings:
            for lid in enc["labels"]:
                if lid != -100:
                    counts[lid] += 1.0
        counts = np.maximum(counts, 1.0)
        raw_w = 1.0 / np.sqrt(counts)
        raw_w = raw_w / raw_w[0]  # normalize relative to 'O'
        weights = np.clip(raw_w, 1.0, 5.0)
        weights[0] = 1.0
        loss_fn = nn.CrossEntropyLoss(weight=torch.tensor(weights, dtype=torch.float32, device=device), ignore_index=-100)
        print("Class weights:", {labels[i]: round(float(weights[i]), 2) for i in range(len(labels))})

    g = torch.Generator()
    g.manual_seed(seed)
    tr_loader = DataLoader(tr_ds, batch_size=batch_size, shuffle=True, generator=g)
    va_loader = DataLoader(va_ds, batch_size=eval_bs, shuffle=False)
    te_loader = DataLoader(te_ds, batch_size=eval_bs, shuffle=False)

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=float(t_cfg["weight_decay"]))
    total_steps = len(tr_loader) * epochs
    warmup_steps = int(total_steps * float(t_cfg["warmup_ratio"]))
    if args.cosine_lr:
        sched = get_cosine_schedule_with_warmup(opt, warmup_steps, total_steps)
    else:
        sched = get_linear_schedule_with_warmup(opt, warmup_steps, total_steps)

    exp_dir = ROOT / "experiments"
    exp_dir.mkdir(parents=True, exist_ok=True)
    mlflow.set_tracking_uri(f"sqlite:///{exp_dir / 'mlflow.db'}")
    mlflow.set_experiment(t_cfg["mlflow_experiment"])

    safe_name = model_name.replace("/", "__")
    run_label = args.run_name or f"{safe_name}_ep{epochs}_n{len(tr_ds)}"
    ckpt_dir = ROOT / "models" / "checkpoints" / run_label
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    manifest_path = ROOT / "data" / "raw" / "manifest.json"
    data_hash = manifest_path.read_text()[:64] if manifest_path.exists() else "unhashed"

    best_f1 = -1.0
    no_improve = 0
    t0 = time.time()

    with mlflow.start_run(run_name=run_label):
        mlflow.log_params({
            "model_name": model_name,
            "two_stage": args.two_stage,
            "stage1_epochs": args.stage1_epochs if args.two_stage else 0,
            "epochs": epochs,
            "batch_size": batch_size,
            "lr": lr,
            "seed": seed,
            "device": str(device),
            "train_docs": len(tr_ds),
            "val_docs": len(va_ds),
            "test_docs": len(te_ds),
            "manifest_prefix": data_hash,
        })

        # Stage 1 (Optional): Freeze BERT encoder, warm up newly initialized classifier head
        if args.two_stage:
            print(f"\n--- Stage 1: Frozen BERT Backbone ({args.stage1_epochs} epochs, lr={args.stage1_lr}) ---")
            for name, param in model.named_parameters():
                param.requires_grad = name.startswith("classifier.")
            s1_opt = torch.optim.AdamW(filter(lambda p: p.requires_grad, model.parameters()), lr=args.stage1_lr, weight_decay=float(t_cfg["weight_decay"]))
            for s1_ep in range(1, args.stage1_epochs + 1):
                model.train()
                s1_loss = 0.0
                for batch in tr_loader:
                    batch = {k: v.to(device) for k, v in batch.items()}
                    s1_opt.zero_grad(set_to_none=True)
                    loss = model(**batch).loss
                    loss.backward()
                    s1_opt.step()
                    s1_loss += float(loss.item())
                v_loss, v_m = eval_loop(model, va_loader, device, id2label)
                print(f"Stage 1 Epoch {s1_ep}/{args.stage1_epochs} | tr_loss={s1_loss / max(len(tr_loader), 1):.4f} | val_loss={v_loss:.4f} | val_F1={v_m['entity_f1']:.4f}")
                if v_m["entity_f1"] > best_f1:
                    best_f1 = v_m["entity_f1"]
                    model.save_pretrained(ckpt_dir)
                    tokenizer.save_pretrained(ckpt_dir)
            for param in model.parameters():
                param.requires_grad = True
            print(f"\n--- Stage 2: Unfrozen Full Fine-Tuning ({epochs} epochs, lr={lr}) ---")

        for ep in range(1, epochs + 1):
            model.train()
            tr_loss = 0.0
            for step, batch in enumerate(tr_loader):
                batch = {k: v.to(device) for k, v in batch.items()}
                opt.zero_grad(set_to_none=True)
                out = model(**batch)
                if loss_fn is not None:
                    loss = loss_fn(out.logits.view(-1, len(labels)), batch["labels"].view(-1))
                else:
                    loss = out.loss
                if torch.isnan(loss) or torch.isinf(loss):
                    raise RuntimeError(f"NaN/Inf loss detected at epoch {ep}, step {step}!")
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), float(t_cfg["max_grad_norm"]))
                opt.step()
                sched.step()
                tr_loss += float(loss.item())

            avg_tr_loss = tr_loss / max(len(tr_loader), 1)
            val_loss, val_m = eval_loop(model, va_loader, device, id2label)

            mlflow.log_metrics({
                "train_loss": avg_tr_loss,
                "val_loss": val_loss,
                "val_precision": val_m["precision"],
                "val_recall": val_m["recall"],
                "val_entity_f1": val_m["entity_f1"],
            }, step=ep)

            print(
                f"Epoch {ep}/{epochs} | tr_loss={avg_tr_loss:.4f} | val_loss={val_loss:.4f} | "
                f"val_P={val_m['precision']:.4f} | val_R={val_m['recall']:.4f} | val_F1={val_m['entity_f1']:.4f} | "
                f"non_O={val_m['non_o_pred_tokens']}"
            )
            if val_m["non_o_pred_tokens"] == 0:
                print("WARNING: Model predicted only O-class on validation this epoch.")

            if val_m["entity_f1"] > best_f1:
                best_f1 = val_m["entity_f1"]
                no_improve = 0
                model.save_pretrained(ckpt_dir)
                tokenizer.save_pretrained(ckpt_dir)
            else:
                no_improve += 1
                if no_improve >= patience:
                    print(f"Early stopping triggered at epoch {ep} (best val_F1={best_f1:.4f}).")
                    break

        # Final evaluation on untouched test split using best saved checkpoint
        _, best_model, _, _ = build_tokenizer_and_model(str(ckpt_dir), labels)
        best_model.to(device)
        test_loss, test_m = eval_loop(best_model, te_loader, device, id2label)
        runtime_sec = round(time.time() - t0, 1)

        mlflow.log_metrics({
            "test_loss": test_loss,
            "test_precision": test_m["precision"],
            "test_recall": test_m["recall"],
            "test_entity_f1": test_m["entity_f1"],
            "runtime_sec": runtime_sec,
        })

        report_path = ROOT / "experiments" / "metrics" / f"{run_label}_test_report.json"
        report_path.parent.mkdir(parents=True, exist_ok=True)
        report_payload = {
            "run_label": run_label,
            "model_name": model_name,
            "best_val_entity_f1": best_f1,
            "test_loss": round(test_loss, 4),
            "test_metrics": test_m,
            "runtime_sec": runtime_sec,
        }
        report_path.write_text(json.dumps(report_payload, indent=2))
        mlflow.log_artifact(str(report_path))

        csv_log = ROOT / "experiments" / "metrics" / "runs_summary.csv"
        write_header = not csv_log.exists()
        with open(csv_log, "a", newline="") as f:
            w = csv.writer(f)
            if write_header:
                w.writerow(["run_label", "model_name", "train_docs", "best_val_f1", "test_precision", "test_recall", "test_entity_f1", "runtime_sec"])
            w.writerow([run_label, model_name, len(tr_ds), best_f1, test_m["precision"], test_m["recall"], test_m["entity_f1"], runtime_sec])

        print(f"\n=== UNTOUCHED TEST RESULT ({run_label}) ===")
        print(f"Precision={test_m['precision']:.4f} | Recall={test_m['recall']:.4f} | Entity F1={test_m['entity_f1']:.4f} | Runtime={runtime_sec}s")
        print("Per-class:", test_m["per_class"])


if __name__ == "__main__":
    main()
