"""
Paddy Doctor v3 (10-class) fast GPU trainer for Nexora / Krishi Sakhi.

Features:
- Auto-discovers Kaggle Paddy Doctor folder layouts (`train_images/<cls>` or `Train/<cls>`).
- Zero-leakage stratified 70/15/15 Train/Val/Test split.
- Fast frozen-backbone feature caching + Validation-only grid search over:
  - added dense layers: {0, 1, 2}
  - learning rate: {0.1, 0.01} (SGD + Nesterov + CosineAnnealingLR + grad clipping)
- 2-stage fine-tuning (augmented head warmup -> full ConvNeXt-Tiny backbone fine-tune)
  with AMP, optional DataParallel, and strict best-val-accuracy checkpointing.
- Locked test evaluation (with horizontal-flip TTA) and per-class accuracy report.
"""

from __future__ import annotations

import argparse
import copy
import json
import os
import random
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from sklearn.metrics import classification_report, f1_score
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Dataset, TensorDataset
from torchvision import models, transforms

DEFAULT_PADDY_CLASSES: List[str] = [
    "bacterial_leaf_blight",
    "bacterial_leaf_streak",
    "bacterial_panicle_blight",
    "blast",
    "brown_spot",
    "dead_heart",
    "downy_mildew",
    "hispa",
    "normal",
    "tungro",
]

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def set_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def discover_paddy_dataset(
    search_roots: Sequence[Path],
    classes: Sequence[str] = DEFAULT_PADDY_CLASSES,
) -> Tuple[List[str], List[int]]:
    """Find labeled images under any folder containing the 10 class subdirectories."""
    class_to_idx = {c: i for i, c in enumerate(classes)}
    seen_paths: set[str] = set()
    image_paths: List[str] = []
    labels: List[int] = []

    for root in search_roots:
        if not root.exists():
            continue
        for dirpath, dirnames, _ in os.walk(root):
            # Match directories that directly contain >= 8 of the 10 target classes
            matched = [d for d in dirnames if d in class_to_idx]
            if len(matched) < 8:
                continue
            base = Path(dirpath)
            for cls_name in sorted(matched):
                cls_dir = base / cls_name
                idx = class_to_idx[cls_name]
                for p in sorted(cls_dir.iterdir()):
                    if p.is_file() and p.suffix.lower() in IMAGE_EXTS:
                        sp = str(p.resolve())
                        if sp not in seen_paths:
                            seen_paths.add(sp)
                            image_paths.append(sp)
                            labels.append(idx)
    return image_paths, labels


def stratified_split(
    image_paths: Sequence[str],
    labels: Sequence[int],
    seed: int = 42,
) -> Tuple[Tuple[List[str], List[int]], Tuple[List[str], List[int]], Tuple[List[str], List[int]]]:
    """Deterministic 70/15/15 stratified train/val/test split with zero overlap."""
    paths_arr = np.array(image_paths)
    labels_arr = np.array(labels, dtype=np.int64)
    idx = np.arange(len(paths_arr))

    tr_idx, tmp_idx = train_test_split(
        idx, test_size=0.30, stratify=labels_arr, random_state=seed
    )
    va_idx, te_idx = train_test_split(
        tmp_idx, test_size=0.50, stratify=labels_arr[tmp_idx], random_state=seed
    )
    return (
        (paths_arr[tr_idx].tolist(), labels_arr[tr_idx].tolist()),
        (paths_arr[va_idx].tolist(), labels_arr[va_idx].tolist()),
        (paths_arr[te_idx].tolist(), labels_arr[te_idx].tolist()),
    )


class PaddyImageDataset(Dataset):
    """Dataset loading RGB leaf images from disk."""

    def __init__(self, paths: Sequence[str], labels: Sequence[int], transform=None) -> None:
        self.paths = list(paths)
        self.labels = list(labels)
        self.transform = transform

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int]:
        with Image.open(self.paths[idx]) as im:
            img = im.convert("RGB")
        if self.transform is not None:
            img = self.transform(img)
        return img, int(self.labels[idx])


def build_classifier_head(in_features: int, num_classes: int, dense_layers: int) -> nn.Sequential:
    """Build MLP head with 0, 1, or 2 added hidden dense layers."""
    if dense_layers == 0:
        return nn.Sequential(nn.Dropout(0.2), nn.Linear(in_features, num_classes))
    if dense_layers == 1:
        return nn.Sequential(
            nn.Linear(in_features, 512),
            nn.BatchNorm1d(512),
            nn.GELU(),
            nn.Dropout(0.30),
            nn.Linear(512, num_classes),
        )
    if dense_layers == 2:
        return nn.Sequential(
            nn.Linear(in_features, 512),
            nn.BatchNorm1d(512),
            nn.GELU(),
            nn.Dropout(0.30),
            nn.Linear(512, 256),
            nn.BatchNorm1d(256),
            nn.GELU(),
            nn.Dropout(0.20),
            nn.Linear(256, num_classes),
        )
    raise ValueError(f"Unsupported dense_layers={dense_layers}; expected 0, 1, or 2.")


class ConvNeXtFeatureExtractor(nn.Module):
    """ConvNeXt-Tiny backbone returning pooled, LayerNorm-normalized 768-d features."""

    def __init__(self, pretrained: bool = True) -> None:
        super().__init__()
        weights = models.ConvNeXt_Tiny_Weights.IMAGENET1K_V1 if pretrained else None
        backbone = models.convnext_tiny(weights=weights)
        self.features = backbone.features
        self.avgpool = backbone.avgpool
        # Extract LayerNorm(768) + Flatten from classifier[:2]
        self.norm_flatten = nn.Sequential(backbone.classifier[0], backbone.classifier[1])
        self.out_features = backbone.classifier[2].in_features

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        x = self.avgpool(x)
        return self.norm_flatten(x)


class PaddyNet(nn.Module):
    """Complete feature extractor + configurable dense classification head."""

    def __init__(self, extractor: ConvNeXtFeatureExtractor, head: nn.Module) -> None:
        super().__init__()
        self.extractor = extractor
        self.head = head

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feats = self.extractor(x)
        return self.head(feats)


def compute_class_weights(labels: Sequence[int], num_classes: int) -> torch.Tensor:
    counts = np.bincount(np.asarray(labels, dtype=np.int64), minlength=num_classes).astype(np.float64)
    counts = np.maximum(counts, 1.0)
    weights = counts.sum() / (num_classes * counts)
    # Mild dampening so rare classes are boosted without destabilizing SGD
    weights = np.sqrt(weights)
    weights = weights / weights.mean()
    return torch.tensor(weights, dtype=torch.float32)


@torch.no_grad()
def extract_features(
    extractor: nn.Module,
    loader: DataLoader,
    device: torch.device,
    use_amp: bool = True,
) -> Tuple[torch.Tensor, torch.Tensor]:
    extractor.eval()
    feats_list: List[torch.Tensor] = []
    labels_list: List[torch.Tensor] = []
    for imgs, y in loader:
        imgs = imgs.to(device, non_blocking=True)
        with torch.amp.autocast("cuda", enabled=use_amp and device.type == "cuda"):
            f = extractor(imgs)
        feats_list.append(f.float().cpu())
        labels_list.append(y.long().cpu())
    return torch.cat(feats_list, dim=0), torch.cat(labels_list, dim=0)


@dataclass
class HeadSearchResult:
    dense_layers: int
    lr: float
    best_val_acc: float
    best_val_macro_f1: float


def search_head_hyperparams(
    tr_feats: torch.Tensor,
    tr_labels: torch.Tensor,
    va_feats: torch.Tensor,
    va_labels: torch.Tensor,
    num_classes: int,
    class_weights: torch.Tensor,
    dense_candidates: Sequence[int],
    lr_candidates: Sequence[float],
    epochs: int,
    batch_size: int,
    device: torch.device,
) -> Tuple[HeadSearchResult, Dict[str, torch.Tensor], List[HeadSearchResult]]:
    """Fast Validation-only search over added dense layers and LR (0.1 vs 0.01)."""
    tr_ds = TensorDataset(tr_feats, tr_labels)
    tr_loader = DataLoader(tr_ds, batch_size=max(batch_size, 64), shuffle=True)
    va_x = va_feats.to(device)
    va_y_np = va_labels.numpy()

    criterion = nn.CrossEntropyLoss(weight=class_weights.to(device), label_smoothing=0.05)
    in_dim = tr_feats.shape[1]

    best_res: Optional[HeadSearchResult] = None
    best_head_state: Optional[Dict[str, torch.Tensor]] = None
    history: List[HeadSearchResult] = []

    for n_dense in dense_candidates:
        for lr in lr_candidates:
            head = build_classifier_head(in_dim, num_classes, n_dense).to(device)
            opt = torch.optim.SGD(
                head.parameters(), lr=lr, momentum=0.9, nesterov=True, weight_decay=1e-4
            )
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(epochs, 1))

            local_best_acc = -1.0
            local_best_f1 = -1.0
            local_best_state: Optional[Dict[str, torch.Tensor]] = None

            for _ in range(epochs):
                head.train()
                for bx, by in tr_loader:
                    bx, by = bx.to(device), by.to(device)
                    opt.zero_grad(set_to_none=True)
                    loss = criterion(head(bx), by)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(head.parameters(), 1.0)
                    opt.step()
                sched.step()

                head.eval()
                with torch.no_grad():
                    preds = head(va_x).argmax(dim=1).cpu().numpy()
                acc = float((preds == va_y_np).mean())
                mf1 = float(f1_score(va_y_np, preds, average="macro", zero_division=0))
                if (acc, mf1) > (local_best_acc, local_best_f1):
                    local_best_acc = acc
                    local_best_f1 = mf1
                    local_best_state = copy.deepcopy(head.state_dict())

            res = HeadSearchResult(
                dense_layers=n_dense,
                lr=lr,
                best_val_acc=local_best_acc,
                best_val_macro_f1=local_best_f1,
            )
            history.append(res)
            print(
                f"  [HeadSearch] dense_layers={n_dense} lr={lr:.3g} "
                f"-> val_acc={local_best_acc:.4f} val_macro_f1={local_best_f1:.4f}",
                flush=True,
            )
            if best_res is None or (res.best_val_acc, res.best_val_macro_f1) > (
                best_res.best_val_acc,
                best_res.best_val_macro_f1,
            ):
                best_res = res
                best_head_state = local_best_state

    assert best_res is not None and best_head_state is not None
    return best_res, best_head_state, history


@torch.no_grad()
def evaluate_loader(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    use_amp: bool = True,
    tta_hflip: bool = False,
) -> Tuple[float, float, np.ndarray, np.ndarray]:
    model.eval()
    all_preds: List[np.ndarray] = []
    all_targets: List[np.ndarray] = []

    for imgs, y in loader:
        imgs = imgs.to(device, non_blocking=True)
        with torch.amp.autocast("cuda", enabled=use_amp and device.type == "cuda"):
            logits = model(imgs)
            if tta_hflip:
                logits = 0.5 * (logits + model(torch.flip(imgs, dims=[3])))
        all_preds.append(logits.argmax(dim=1).cpu().numpy())
        all_targets.append(y.numpy())

    y_pred = np.concatenate(all_preds)
    y_true = np.concatenate(all_targets)
    acc = float((y_pred == y_true).mean())
    mf1 = float(f1_score(y_true, y_pred, average="macro", zero_division=0))
    return acc, mf1, y_true, y_pred


def unwrap_model(model: nn.Module) -> nn.Module:
    return model.module if isinstance(model, nn.DataParallel) else model


def train_and_evaluate(args: argparse.Namespace) -> Dict:
    set_seed(args.seed)
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda"
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Discover data
    if args.synthetic_smoke:
        tmp_dir = Path(tempfile.mkdtemp(prefix="paddy_smoke_"))
        rng = np.random.default_rng(args.seed)
        for cls_idx, cls_name in enumerate(DEFAULT_PADDY_CLASSES):
            cls_dir = tmp_dir / "train_images" / cls_name
            cls_dir.mkdir(parents=True, exist_ok=True)
            for j in range(12):
                arr = rng.integers(0, 255, size=(64, 64, 3), dtype=np.uint8)
                # Inject weak class signal so model can learn slightly above chance
                arr[:, :, cls_idx % 3] = np.clip(arr[:, :, cls_idx % 3].astype(int) + 40, 0, 255).astype(np.uint8)
                Image.fromarray(arr).save(cls_dir / f"img_{j:03d}.jpg")
        roots = [tmp_dir]
    else:
        roots = [Path(r) for r in args.data_roots]

    paths, labels = discover_paddy_dataset(roots, DEFAULT_PADDY_CLASSES)
    if len(paths) < 50:
        raise RuntimeError(f"Expected >=50 Paddy Doctor images, found {len(paths)} in {roots}")

    (tr_p, tr_y), (va_p, va_y), (te_p, te_y) = stratified_split(paths, labels, seed=args.seed)
    print(
        f"[Data] Total={len(paths)} | Train={len(tr_p)} Val={len(va_p)} Test={len(te_p)} | Device={device}",
        flush=True,
    )

    # 2. Transforms & Loaders
    mean, std = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]
    eval_tf = transforms.Compose([
        transforms.Resize((args.img_size, args.img_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean, std),
    ])
    train_tf = transforms.Compose([
        transforms.RandomResizedCrop(args.img_size, scale=(0.75, 1.0)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomVerticalFlip(p=0.25),
        transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
        transforms.ToTensor(),
        transforms.Normalize(mean, std),
    ])

    num_workers = 0 if args.synthetic_smoke else min(4, os.cpu_count() or 2)
    pin_mem = device.type == "cuda"

    tr_eval_loader = DataLoader(
        PaddyImageDataset(tr_p, tr_y, eval_tf),
        batch_size=args.batch_size * 2,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_mem,
    )
    va_loader = DataLoader(
        PaddyImageDataset(va_p, va_y, eval_tf),
        batch_size=args.batch_size * 2,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_mem,
    )
    te_loader = DataLoader(
        PaddyImageDataset(te_p, te_y, eval_tf),
        batch_size=args.batch_size * 2,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_mem,
    )
    tr_aug_loader = DataLoader(
        PaddyImageDataset(tr_p, tr_y, train_tf),
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=pin_mem,
        drop_last=len(tr_p) > args.batch_size,
    )

    class_weights = compute_class_weights(tr_y, len(DEFAULT_PADDY_CLASSES))

    # 3. Feature extraction cache + Validation-only dense-layer & LR search
    extractor = ConvNeXtFeatureExtractor(pretrained=not args.no_pretrained).to(device)
    print("[Stage 0] Caching frozen backbone features for fast head & LR search...", flush=True)
    tr_feats, tr_feat_y = extract_features(extractor, tr_eval_loader, device, use_amp=use_amp)
    va_feats, va_feat_y = extract_features(extractor, va_loader, device, use_amp=use_amp)

    best_search, best_head_state, search_history = search_head_hyperparams(
        tr_feats=tr_feats,
        tr_labels=tr_feat_y,
        va_feats=va_feats,
        va_labels=va_feat_y,
        num_classes=len(DEFAULT_PADDY_CLASSES),
        class_weights=class_weights,
        dense_candidates=args.dense_candidates,
        lr_candidates=args.lr_candidates,
        epochs=args.head_search_epochs,
        batch_size=args.batch_size,
        device=device,
    )
    print(
        f"[Selected] dense_layers={best_search.dense_layers}, lr={best_search.lr} "
        f"(cached val_acc={best_search.best_val_acc:.4f})",
        flush=True,
    )

    # 4. Assemble full model & initialize best head
    head = build_classifier_head(extractor.out_features, len(DEFAULT_PADDY_CLASSES), best_search.dense_layers)
    head.load_state_dict(best_head_state)
    core_model = PaddyNet(extractor, head).to(device)
    model: nn.Module = nn.DataParallel(core_model) if torch.cuda.device_count() > 1 else core_model

    criterion = nn.CrossEntropyLoss(weight=class_weights.to(device), label_smoothing=0.05)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    ckpt_path = out_dir / "paddy_doctor_v3_best.pt"
    best_val_acc = -1.0
    best_val_f1 = -1.0
    best_epoch_tag = "init"

    def maybe_save_best(epoch_tag: str) -> Tuple[float, float]:
        nonlocal best_val_acc, best_val_f1, best_epoch_tag
        v_acc, v_f1, _, _ = evaluate_loader(model, va_loader, device, use_amp=use_amp)
        if (v_acc, v_f1) > (best_val_acc, best_val_f1):
            best_val_acc = v_acc
            best_val_f1 = v_f1
            best_epoch_tag = epoch_tag
            torch.save(
                {
                    "model_state_dict": copy.deepcopy(unwrap_model(model).state_dict()),
                    "classes": DEFAULT_PADDY_CLASSES,
                    "dense_layers": best_search.dense_layers,
                    "selected_lr": best_search.lr,
                    "best_val_acc": best_val_acc,
                    "best_val_macro_f1": best_val_f1,
                    "best_epoch_tag": best_epoch_tag,
                    "img_size": args.img_size,
                    "backbone": "convnext_tiny",
                },
                ckpt_path,
            )
        return v_acc, v_f1

    # Stage 1: Augmented head warmup
    for p in unwrap_model(model).extractor.parameters():
        p.requires_grad = False
    for p in unwrap_model(model).head.parameters():
        p.requires_grad = True

    if args.warmup_epochs > 0:
        opt1 = torch.optim.SGD(
            unwrap_model(model).head.parameters(),
            lr=best_search.lr,
            momentum=0.9,
            nesterov=True,
            weight_decay=1e-4,
        )
        sched1 = torch.optim.lr_scheduler.CosineAnnealingLR(opt1, T_max=args.warmup_epochs)
        print(f"[Stage 1] Augmented head warmup ({args.warmup_epochs} epochs, lr={best_search.lr})...", flush=True)
        for ep in range(1, args.warmup_epochs + 1):
            model.train()
            tr_loss = 0.0
            for imgs, y in tr_aug_loader:
                imgs, y = imgs.to(device, non_blocking=True), y.to(device, non_blocking=True)
                opt1.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", enabled=use_amp):
                    loss = criterion(model(imgs), y)
                scaler.scale(loss).backward()
                scaler.unscale_(opt1)
                torch.nn.utils.clip_grad_norm_(unwrap_model(model).head.parameters(), 1.0)
                scaler.step(opt1)
                scaler.update()
                tr_loss += float(loss.item()) * len(y)
            sched1.step()
            v_acc, v_f1 = maybe_save_best(f"stage1_ep{ep}")
            print(
                f"  [Stage1] Epoch {ep:02d}/{args.warmup_epochs:02d} | tr_loss={tr_loss/len(tr_p):.4f} "
                f"| val_acc={v_acc:.4f} | best_val_acc={best_val_acc:.4f}",
                flush=True,
            )

    # Stage 2: Full backbone + head fine-tuning
    for p in unwrap_model(model).parameters():
        p.requires_grad = True

    if args.finetune_epochs > 0:
        backbone_lr = best_search.lr * 0.05
        head_lr = best_search.lr * 0.25
        opt2 = torch.optim.SGD(
            [
                {"params": unwrap_model(model).extractor.parameters(), "lr": backbone_lr},
                {"params": unwrap_model(model).head.parameters(), "lr": head_lr},
            ],
            momentum=0.9,
            nesterov=True,
            weight_decay=1e-4,
        )
        sched2 = torch.optim.lr_scheduler.CosineAnnealingLR(opt2, T_max=args.finetune_epochs)
        print(
            f"[Stage 2] Full fine-tune ({args.finetune_epochs} epochs, "
            f"backbone_lr={backbone_lr:.4f}, head_lr={head_lr:.4f})...",
            flush=True,
        )
        for ep in range(1, args.finetune_epochs + 1):
            model.train()
            tr_loss = 0.0
            for imgs, y in tr_aug_loader:
                imgs, y = imgs.to(device, non_blocking=True), y.to(device, non_blocking=True)
                opt2.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", enabled=use_amp):
                    loss = criterion(model(imgs), y)
                scaler.scale(loss).backward()
                scaler.unscale_(opt2)
                torch.nn.utils.clip_grad_norm_(unwrap_model(model).parameters(), 1.0)
                scaler.step(opt2)
                scaler.update()
                tr_loss += float(loss.item()) * len(y)
            sched2.step()
            v_acc, v_f1 = maybe_save_best(f"stage2_ep{ep}")
            print(
                f"  [Stage2] Epoch {ep:02d}/{args.finetune_epochs:02d} | tr_loss={tr_loss/len(tr_p):.4f} "
                f"| val_acc={v_acc:.4f} | val_f1={v_f1:.4f} | best_val_acc={best_val_acc:.4f}",
                flush=True,
            )

    if not ckpt_path.exists():
        maybe_save_best("fallback")

    # 5. Reload best checkpoint and evaluate ONCE on locked test set
    best_ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    unwrap_model(model).load_state_dict(best_ckpt["model_state_dict"])

    test_acc, test_f1, y_true, y_pred = evaluate_loader(
        model, te_loader, device, use_amp=use_amp, tta_hflip=True
    )
    report = classification_report(
        y_true, y_pred, target_names=DEFAULT_PADDY_CLASSES, output_dict=True, zero_division=0
    )
    elapsed = time.time() - t0
    print(
        f"\n[TEST] Best checkpoint ({best_ckpt['best_epoch_tag']}) | "
        f"test_acc={test_acc:.4f} | test_macro_f1={test_f1:.4f} | elapsed={elapsed:.1f}s",
        flush=True,
    )
    for cls_name in DEFAULT_PADDY_CLASSES:
        c = report[cls_name]
        print(
            f"  {cls_name:26s} | acc/recall={c['recall']:.4f} | prec={c['precision']:.4f} | "
            f"f1={c['f1-score']:.4f} | n={int(c['support'])}",
            flush=True,
        )

    summary = {
        "backbone": "convnext_tiny",
        "img_size": args.img_size,
        "selected_dense_layers": best_search.dense_layers,
        "selected_lr": best_search.lr,
        "best_epoch_tag": best_ckpt["best_epoch_tag"],
        "best_val_acc": best_val_acc,
        "best_val_macro_f1": best_val_f1,
        "test_acc": test_acc,
        "test_macro_f1": test_f1,
        "elapsed_sec": elapsed,
        "search_history": [r.__dict__ for r in search_history],
        "per_class_report": report,
        "checkpoint_path": str(ckpt_path),
    }
    metrics_path = out_dir / "paddy_doctor_v3_metrics.json"
    metrics_path.write_text(json.dumps(summary, indent=2))
    return summary


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train Paddy Doctor v3 (ConvNeXt-Tiny + Dense/LR Search)")
    p.add_argument(
        "--data-roots",
        nargs="+",
        default=["/kaggle/input", str(Path(__file__).resolve().parents[1] / "data")],
    )
    p.add_argument("--output-dir", default="outputs/paddy_doctor_v3")
    p.add_argument("--img-size", type=int, default=288)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--head-search-epochs", type=int, default=25)
    p.add_argument("--warmup-epochs", type=int, default=4)
    p.add_argument("--finetune-epochs", type=int, default=14)
    p.add_argument("--dense-candidates", nargs="+", type=int, default=[0, 1, 2])
    p.add_argument("--lr-candidates", nargs="+", type=float, default=[0.1, 0.01])
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--no-pretrained", action="store_true")
    p.add_argument("--synthetic-smoke", action="store_true")
    return p.parse_args(argv)


if __name__ == "__main__":
    train_and_evaluate(parse_args())
