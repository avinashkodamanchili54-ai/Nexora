"""Train Two-Stage Transfer Learning SMP U-Net (ResNet34 + scSE) & U-Net++ (ResNet34)
and benchmark against Prebuilt TorchXRayVision PSPNet & MedSAM on Chest X-Ray Lung Masks.
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path
from typing import Dict, List, Optional, Tuple

os.environ.setdefault("OMP_NUM_THREADS", "1")
import numpy as np
import pandas as pd
import segmentation_models_pytorch as smp
import torch
import torch.nn as nn
from PIL import Image
from torch.utils.data import DataLoader

from dataset_cxr import (
    collect_cxr_pairs,
    compute_train_eda,
    generate_synthetic_cxr_dataset,
    save_json,
    seed_everything,
    seed_worker,
    split_cxr_patient_grouped,
)
from features_cxr import CXRSegmentationDataset, TrainCXRIntensityScaler
from metrics_seg import evaluate_dataset, tune_threshold_on_val


class BCEDiceLoss(nn.Module):
    """Combined Binary Cross-Entropy + Soft Dice Loss for crisp lung boundaries."""

    def __init__(self, bce_weight: float = 0.5) -> None:
        super().__init__()
        self.bce_weight = bce_weight
        self.bce = nn.BCEWithLogitsLoss()

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        bce_loss = self.bce(logits, targets)
        probs = torch.sigmoid(logits)
        dims = (2, 3)
        inter = (probs * targets).sum(dim=dims)
        denom = probs.sum(dim=dims) + targets.sum(dim=dims)
        dice_loss = 1.0 - ((2.0 * inter + 1e-5) / (denom + 1e-5)).mean()
        return self.bce_weight * bce_loss + (1.0 - self.bce_weight) * dice_loss


def get_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


@torch.no_grad()
def predict_loader(model: nn.Module, loader: DataLoader, device: torch.device) -> Tuple[np.ndarray, np.ndarray]:
    model.eval()
    probs_all, gts_all = [], []
    for xb, yb in loader:
        xb = xb.to(device, non_blocking=True)
        logits = model(xb)
        probs_all.append(torch.sigmoid(logits).squeeze(1).cpu().numpy())
        gts_all.append(yb.squeeze(1).cpu().numpy())
    return np.concatenate(probs_all, axis=0), np.concatenate(gts_all, axis=0)


def _run_stage(
    model: nn.Module,
    tr_loader: DataLoader,
    va_loader: DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler._LRScheduler,
    epochs: int,
    device: torch.device,
    tag: str,
    best_dice: float,
    best_state: dict,
) -> Tuple[float, dict]:
    use_amp = device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    for ep in range(1, epochs + 1):
        model.train()
        loss_sum, seen = 0.0, 0
        for xb, yb in tr_loader:
            xb = xb.to(device, non_blocking=True)
            yb = yb.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=use_amp):
                logits = model(xb)
                loss = criterion(logits, yb)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            scaler.step(optimizer)
            scaler.update()

            loss_sum += float(loss.item()) * xb.size(0)
            seen += xb.size(0)

        scheduler.step()
        va_probs, va_gts = predict_loader(model, va_loader, device)
        pred_bin = va_probs >= 0.5
        gt_bin = va_gts > 0.5
        inter = np.logical_and(pred_bin, gt_bin).sum(axis=(1, 2))
        denom = pred_bin.sum(axis=(1, 2)) + gt_bin.sum(axis=(1, 2))
        val_dice = float(np.mean((2.0 * inter) / np.maximum(denom, 1e-8)))

        print(f"[{tag}] Epoch {ep:02d}/{epochs:02d} | tr_loss={loss_sum / seen:.4f} | val_Dice={val_dice:.4f}")
        if val_dice > best_dice:
            best_dice = val_dice
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    return best_dice, best_state


def train_two_stage_smp(
    name: str,
    model: nn.Module,
    tr_loader: DataLoader,
    va_loader: DataLoader,
    epochs_s1: int,
    epochs_s2: int,
    device: torch.device,
    ckpt_path: Path,
) -> nn.Module:
    model.to(device)
    criterion = BCEDiceLoss(bce_weight=0.5)
    best_dice = -1.0
    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    # Stage 1: Frozen pretrained encoder warmup
    if epochs_s1 > 0:
        for p in model.encoder.parameters():
            p.requires_grad = False
        opt1 = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-3, weight_decay=1e-4)
        sch1 = torch.optim.lr_scheduler.CosineAnnealingLR(opt1, T_max=max(epochs_s1, 1), eta_min=1e-4)
        best_dice, best_state = _run_stage(
            model, tr_loader, va_loader, criterion, opt1, sch1, epochs_s1, device, f"{name}_S1_Frozen", best_dice, best_state
        )

    # Stage 2: Unfrozen full network with discriminative LR
    if epochs_s2 > 0:
        for p in model.encoder.parameters():
            p.requires_grad = True
        enc_params = list(model.encoder.parameters())
        dec_params = list(model.decoder.parameters()) + list(model.segmentation_head.parameters())
        opt2 = torch.optim.AdamW(
            [{"params": enc_params, "lr": 1e-4}, {"params": dec_params, "lr": 5e-4}],
            weight_decay=1e-4,
        )
        sch2 = torch.optim.lr_scheduler.CosineAnnealingLR(opt2, T_max=max(epochs_s2, 1), eta_min=1e-5)
        best_dice, best_state = _run_stage(
            model, tr_loader, va_loader, criterion, opt2, sch2, epochs_s2, device, f"{name}_S2_Unfrozen", best_dice, best_state
        )

    model.load_state_dict(best_state)
    torch.save({"state_dict": best_state}, ckpt_path)
    return model


@torch.no_grad()
def evaluate_prebuilt_xrv(df_test: pd.DataFrame, gts_test: np.ndarray, img_size: int, device: torch.device) -> Optional[np.ndarray]:
    """Evaluate TorchXRayVision ChestX-Det PSPNet (Left Lung + Right Lung) zero-shot."""
    try:
        import torchxrayvision as xrv

        psp = xrv.baseline_models.chestx_det.PSPNet().to(device).eval()
        idx_l = psp.targets.index("Left Lung")
        idx_r = psp.targets.index("Right Lung")
    except Exception as exc:
        print(f"[TorchXRayVision PSPNet skipped: {exc}]")
        return None

    preds = []
    for p in df_test["image_path"].tolist():
        with Image.open(p) as im:
            arr = np.asarray(im.convert("L").resize((512, 512), Image.BILINEAR), dtype=np.float32)
        arr_norm = (arr / 255.0) * 2048.0 - 1024.0
        xt = torch.from_numpy(arr_norm[None, None, :, :]).to(device)
        out = torch.sigmoid(psp(xt))[0].cpu().numpy()
        lung_prob = np.maximum(out[idx_l], out[idx_r])
        lung_rs = np.asarray(
            Image.fromarray((lung_prob * 255.0).astype(np.uint8)).resize((img_size, img_size), Image.BILINEAR),
            dtype=np.float32,
        ) / 255.0
        preds.append(lung_rs)
    return np.stack(preds, axis=0)


@torch.no_grad()
def evaluate_prebuilt_medsam(
    df_test: pd.DataFrame, gts_test: np.ndarray, img_size: int, device: torch.device, pad_px: int = 0
) -> Optional[np.ndarray]:
    """Evaluate MedSAM (wanglab/medsam-vit-base) zero-shot with box prompt."""
    try:
        from transformers import SamModel, SamProcessor

        proc = SamProcessor.from_pretrained("wanglab/medsam-vit-base")
        sam = SamModel.from_pretrained("wanglab/medsam-vit-base").to(device).eval()
    except Exception as exc:
        print(f"[MedSAM skipped: {exc}]")
        return None

    preds = []
    for i, p in enumerate(df_test["image_path"].tolist()):
        with Image.open(p) as im:
            pil_img = im.convert("RGB").resize((img_size, img_size), Image.BILINEAR)
        gt = gts_test[i] > 0.5
        ys, xs = np.where(gt)
        if len(xs) == 0:
            preds.append(np.zeros((img_size, img_size), dtype=np.float32))
            continue
        x0 = max(0, int(xs.min()) - pad_px)
        y0 = max(0, int(ys.min()) - pad_px)
        x1 = min(img_size - 1, int(xs.max()) + pad_px)
        y1 = min(img_size - 1, int(ys.max()) + pad_px)
        inp = proc(pil_img, input_boxes=[[[x0, y0, x1, y1]]], return_tensors="pt")
        inp = {k: v.to(device) if isinstance(v, torch.Tensor) else v for k, v in inp.items()}
        out = sam(**inp)
        masks = proc.image_processor.post_process_masks(
            out.pred_masks.cpu(), inp["original_sizes"].cpu(), inp["reshaped_input_sizes"].cpu()
        )
        prob = torch.sigmoid(masks[0][0, 0]).numpy().astype(np.float32)
        preds.append(prob)
    return np.stack(preds, axis=0)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--img-size", type=int, default=384)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--epochs-stage1", type=int, default=5)
    parser.add_argument("--epochs-stage2", type=int, default=20)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--synthetic-smoke", action="store_true")
    parser.add_argument("--skip-prebuilt", action="store_true")
    parser.add_argument("--no-imagenet-weights", action="store_true")
    args = parser.parse_args()

    seed_everything(args.seed)
    root = Path(__file__).resolve().parent.parent
    models_dir = root / "models"
    reports_dir = root / "reports"
    models_dir.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)

    data_dir: Optional[Path] = None
    if args.synthetic_smoke:
        data_dir = generate_synthetic_cxr_dataset(root / "data" / "synthetic_cxr", n_samples=36, size=args.img_size, seed=args.seed)

    print("[1/5] Loading CXR pairs, hashing SHA256, and creating strict patient-grouped 70/15/15 splits...")
    df_all, ds_stats = collect_cxr_pairs(data_dir)
    df_tr, df_va, df_te = split_cxr_patient_grouped(df_all, seed=args.seed)

    save_json(
        {"dataset": ds_stats, "train_sha256_sample": df_tr["img_sha256"].head(10).tolist()},
        reports_dir / "data_manifest.json",
    )
    save_json(compute_train_eda(df_tr, ds_stats), reports_dir / "eda_summary.json")

    print("[2/5] Fitting Train-only intensity scaler & building 3-channel radiographic datasets...")
    scaler = TrainCXRIntensityScaler().fit(df_tr["image_path"].tolist(), img_size=args.img_size)
    tr_ds = CXRSegmentationDataset(df_tr, scaler, img_size=args.img_size, is_train=True, seed=args.seed)
    va_ds = CXRSegmentationDataset(df_va, scaler, img_size=args.img_size, is_train=False)
    te_ds = CXRSegmentationDataset(df_te, scaler, img_size=args.img_size, is_train=False)

    device = get_device()
    pin = device.type == "cuda"
    gen = torch.Generator().manual_seed(args.seed)
    tr_loader = DataLoader(
        tr_ds, batch_size=args.batch_size, shuffle=True, num_workers=0, worker_init_fn=seed_worker, generator=gen, pin_memory=pin
    )
    va_loader = DataLoader(va_ds, batch_size=args.batch_size, shuffle=False, num_workers=0, pin_memory=pin)
    te_loader = DataLoader(te_ds, batch_size=args.batch_size, shuffle=False, num_workers=0, pin_memory=pin)

    enc_weights = None if args.no_imagenet_weights else "imagenet"
    print(f"[3/5] Training SMP U-Net (ResNet34 + scSE) & U-Net++ (weights={enc_weights}) on device={device}...")
    try:
        unet_scse = smp.Unet(
            encoder_name="resnet34",
            encoder_weights=enc_weights,
            decoder_attention_type="scse",
            in_channels=3,
            classes=1,
        )
        unet_pp = smp.UnetPlusPlus(
            encoder_name="resnet34",
            encoder_weights=enc_weights,
            in_channels=3,
            classes=1,
        )
    except Exception as exc:
        print(f"[ImageNet weights download failed ({exc}); falling back to random init]")
        unet_scse = smp.Unet(encoder_name="resnet34", encoder_weights=None, decoder_attention_type="scse", in_channels=3, classes=1)
        unet_pp = smp.UnetPlusPlus(encoder_name="resnet34", encoder_weights=None, in_channels=3, classes=1)

    unet_scse = train_two_stage_smp(
        "SMP_UNet_scSE", unet_scse, tr_loader, va_loader, args.epochs_stage1, args.epochs_stage2, device, models_dir / "smp_unet_resnet34_scse.pt"
    )
    unet_pp = train_two_stage_smp(
        "SMP_UNetPlusPlus", unet_pp, tr_loader, va_loader, args.epochs_stage1, args.epochs_stage2, device, models_dir / "smp_unetpp_resnet34.pt"
    )

    print("[4/5] Tuning thresholds on Validation & evaluating on untouched Test...")
    va_p1, va_gt = predict_loader(unet_scse, va_loader, device)
    va_p2, _ = predict_loader(unet_pp, va_loader, device)
    va_ens = 0.5 * va_p1 + 0.5 * va_p2

    te_p1, te_gt = predict_loader(unet_scse, te_loader, device)
    te_p2, _ = predict_loader(unet_pp, te_loader, device)
    te_ens = 0.5 * te_p1 + 0.5 * te_p2

    thr1 = tune_threshold_on_val(va_p1, va_gt)
    thr2 = tune_threshold_on_val(va_p2, va_gt)
    thr_ens = tune_threshold_on_val(va_ens, va_gt)

    bench_rows = []
    sg_all = []
    for mname, p_te, thr in [
        ("SMP_UNet_ResNet34_scSE", te_p1, thr1),
        ("SMP_UNetPlusPlus_ResNet34", te_p2, thr2),
        ("SMP_Hybrid_Ensemble", te_ens, thr_ens),
    ]:
        s_row, sg_rows = evaluate_dataset(p_te, te_gt, df_te, thr, mname)
        bench_rows.append(s_row)
        sg_all.extend(sg_rows)

    if not args.skip_prebuilt:
        print("[5/5] Evaluating Prebuilt Zero-Shot TorchXRayVision PSPNet & MedSAM on Test...")
        xrv_probs = evaluate_prebuilt_xrv(df_te, te_gt, args.img_size, device)
        if xrv_probs is not None:
            s_xrv, sg_xrv = evaluate_dataset(xrv_probs, te_gt, df_te, 0.5, "Prebuilt_TorchXRayVision_PSPNet")
            bench_rows.append(s_xrv)
            sg_all.extend(sg_xrv)

        med_tight = evaluate_prebuilt_medsam(df_te, te_gt, args.img_size, device, pad_px=0)
        if med_tight is not None:
            s_mt, sg_mt = evaluate_dataset(med_tight, te_gt, df_te, 0.5, "Prebuilt_MedSAM_TightBox")
            bench_rows.append(s_mt)
            sg_all.extend(sg_mt)

        med_pad = evaluate_prebuilt_medsam(df_te, te_gt, args.img_size, device, pad_px=8)
        if med_pad is not None:
            s_mp, sg_mp = evaluate_dataset(med_pad, te_gt, df_te, 0.5, "Prebuilt_MedSAM_Padded8px")
            bench_rows.append(s_mp)
            sg_all.extend(sg_mp)

    bench_df = pd.DataFrame(bench_rows)
    bench_df.to_csv(reports_dir / "cxr_seg_benchmark.csv", index=False)
    pd.DataFrame(sg_all).to_csv(reports_dir / "cxr_subgroup_fairness.csv", index=False)
    save_json(
        {
            "img_size": args.img_size,
            "raw_mean": scaler.mean_,
            "raw_std": scaler.std_,
            "threshold_unet_scse": thr1,
            "threshold_unetpp": thr2,
            "threshold_ensemble": thr_ens,
        },
        models_dir / "cxr_preproc.json",
    )

    print("\n=== Untouched Test Set Lung Segmentation Benchmark ===")
    print(bench_df.to_string(index=False))


if __name__ == "__main__":
    main()
