"""3D Multimodal Brain Tumour MRI Segmentation (MSD Task01_BrainTumour: FLAIR/T1/T1gd/T2).
Compares MONAI SegResNet (3D), MONAI DynUNet (nnU-Net-style 3D), and Prebuilt MedSAM
with strict patient-level 70/15/15 splits, AMP, sliding-window inference, and WT/TC/ET Dice.
"""

from __future__ import annotations

import argparse
import os
import tarfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

os.environ.setdefault("OMP_NUM_THREADS", "1")
import nibabel as nib
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from monai.inferers import sliding_window_inference
from monai.losses import DiceCELoss
from monai.networks.nets import DynUNet, SegResNet
from PIL import Image
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Dataset

from dataset_cxr import save_json, seed_everything, seed_worker
from metrics_seg import compute_hd95

MSD_BRATS_GDRIVE_ID = "1A2IU8Sgea1h3fYLpYtFb2v7NYdMjvEhU"


def resolve_or_download_brats_dir() -> Path:
    """Locate Task01_BrainTumour locally, in /kaggle/input, or download to /tmp/msd_brats."""
    here = Path(__file__).resolve().parent.parent
    candidates = [
        here / "data" / "Task01_BrainTumour",
        here.parent / "data" / "msd" / "Task01_BrainTumour",
        Path("/tmp/msd_brats/Task01_BrainTumour"),
    ]
    for c in candidates:
        if (c / "imagesTr").exists() and (c / "labelsTr").exists():
            return c
    kaggle_input = Path("/kaggle/input")
    if kaggle_input.exists():
        for p in kaggle_input.rglob("Task01_BrainTumour"):
            if (p / "imagesTr").exists() and (p / "labelsTr").exists():
                return p

    import gdown

    dl_root = Path("/tmp/msd_brats")
    dl_root.mkdir(parents=True, exist_ok=True)
    tar_p = dl_root / "Task01_BrainTumour.tar"
    if not tar_p.exists():
        print(f"Downloading Task01_BrainTumour.tar to {tar_p} (keeps /kaggle/working clean)...")
        gdown.download(id=MSD_BRATS_GDRIVE_ID, output=str(tar_p), quiet=False)
    print(f"Extracting {tar_p} ...")
    with tarfile.open(tar_p, "r") as tf:
        tf.extractall(dl_root)
    tar_p.unlink(missing_ok=True)
    return dl_root / "Task01_BrainTumour"


def collect_brats_volumes(task_dir: Path) -> pd.DataFrame:
    imgs = sorted([p for p in (task_dir / "imagesTr").glob("*.nii.gz") if not p.name.startswith("._")])
    lbls = {p.name: p for p in (task_dir / "labelsTr").glob("*.nii.gz") if not p.name.startswith("._")}
    rows = []
    for ip in imgs:
        if ip.name in lbls:
            pid = ip.name.replace(".nii.gz", "")
            rows.append({"patient_id": pid, "image_path": str(ip), "label_path": str(lbls[ip.name])})
    return pd.DataFrame(rows)


def split_brats_patients(df: pd.DataFrame, seed: int = 42) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    tr_df, tmp_df = train_test_split(df, train_size=0.70, random_state=seed)
    va_df, te_df = train_test_split(tmp_df, train_size=0.50, random_state=seed)
    assert set(tr_df["patient_id"]).isdisjoint(set(va_df["patient_id"]))
    assert set(tr_df["patient_id"]).isdisjoint(set(te_df["patient_id"]))
    assert set(va_df["patient_id"]).isdisjoint(set(te_df["patient_id"]))
    return tr_df.reset_index(drop=True), va_df.reset_index(drop=True), te_df.reset_index(drop=True)


def normalize_4ch_mri(vol_hwcd: np.ndarray) -> np.ndarray:
    """Per-volume, per-modality nonzero z-score normalization: (H, W, D, 4) -> (4, H, W, D)."""
    x = np.transpose(vol_hwcd.astype(np.float32), (3, 0, 1, 2))  # (4, H, W, D)
    for c in range(x.shape[0]):
        nz = x[c] != 0
        if nz.any():
            m = float(x[c][nz].mean())
            s = max(float(x[c][nz].std()), 1e-4)
            x[c][nz] = (x[c][nz] - m) / s
    return np.clip(x, -5.0, 5.0).astype(np.float32)


def labels_to_brats_regions(lbl_hwd: np.ndarray) -> np.ndarray:
    """Convert MSD labels {0,1,2,3} into 3 clinical BraTS regions [WT, TC, ET] (3, H, W, D)."""
    wt = (lbl_hwd > 0).astype(np.float32)
    tc = np.isin(lbl_hwd, [2, 3]).astype(np.float32)
    et = (lbl_hwd == 3).astype(np.float32)
    return np.stack([wt, tc, et], axis=0).astype(np.float32)


class BraTS3DPatchDataset(Dataset):
    """Loads 4-channel 3D MRI volumes; returns random 3D patches for Train or full volume for Eval."""

    def __init__(
        self,
        df: pd.DataFrame,
        patch_size: Tuple[int, int, int] = (96, 96, 96),
        is_train: bool = False,
        seed: int = 42,
    ) -> None:
        self.df = df.reset_index(drop=True)
        self.patch_size = patch_size
        self.is_train = is_train
        self.rng = np.random.default_rng(seed)

    def __len__(self) -> int:
        return len(self.df)

    def _random_crop_or_pad(self, img: np.ndarray, msk: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        ph, pw, pd_ = self.patch_size
        _, h, w, d = img.shape
        pad_h, pad_w, pad_d = max(ph - h, 0), max(pw - w, 0), max(pd_ - d, 0)
        if pad_h or pad_w or pad_d:
            img = np.pad(img, ((0, 0), (0, pad_h), (0, pad_w), (0, pad_d)))
            msk = np.pad(msk, ((0, 0), (0, pad_h), (0, pad_w), (0, pad_d)))
            _, h, w, d = img.shape

        # Bias 75% of crops toward tumor foreground so 3D training converges rapidly
        fg = np.argwhere(msk[0] > 0.5)
        if len(fg) > 0 and self.rng.random() < 0.75:
            cy, cx, cz = fg[int(self.rng.integers(0, len(fg)))]
            y0 = int(np.clip(cy - ph // 2, 0, h - ph))
            x0 = int(np.clip(cx - pw // 2, 0, w - pw))
            z0 = int(np.clip(cz - pd_ // 2, 0, d - pd_))
        else:
            y0 = int(self.rng.integers(0, max(h - ph + 1, 1)))
            x0 = int(self.rng.integers(0, max(w - pw + 1, 1)))
            z0 = int(self.rng.integers(0, max(d - pd_ + 1, 1)))

        img_p = img[:, y0 : y0 + ph, x0 : x0 + pw, z0 : z0 + pd_]
        msk_p = msk[:, y0 : y0 + ph, x0 : x0 + pw, z0 : z0 + pd_]
        return img_p, msk_p

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        row = self.df.iloc[idx]
        vol = nib.load(row["image_path"]).get_fdata()
        lbl = nib.load(row["label_path"]).get_fdata()
        img = normalize_4ch_mri(vol)
        msk = labels_to_brats_regions(lbl)

        if self.is_train:
            img, msk = self._random_crop_or_pad(img, msk)
            for ax in (1, 2, 3):
                if self.rng.random() < 0.5:
                    img = np.ascontiguousarray(np.flip(img, axis=ax))
                    msk = np.ascontiguousarray(np.flip(msk, axis=ax))
        return torch.from_numpy(img), torch.from_numpy(msk)


def compute_region_dice_iou(pred_bin: np.ndarray, gt_bin: np.ndarray) -> Tuple[float, float]:
    p, g = pred_bin.astype(bool), gt_bin.astype(bool)
    if not p.any() and not g.any():
        return 1.0, 1.0
    inter = float(np.logical_and(p, g).sum())
    union = float(np.logical_or(p, g).sum())
    denom = float(p.sum() + g.sum())
    return (2.0 * inter) / max(denom, 1e-8), inter / max(union, 1e-8)


@torch.no_grad()
def evaluate_3d_model(
    model: nn.Module,
    loader: DataLoader,
    roi_size: Tuple[int, int, int],
    device: torch.device,
    model_name: str,
) -> Dict[str, Any]:
    model.eval()
    d_wt, d_tc, d_et, ious = [], [], [], []
    use_amp = device.type == "cuda"
    for xb, yb in loader:
        xb = xb.to(device)
        with torch.amp.autocast("cuda", enabled=use_amp):
            logits = sliding_window_inference(xb, roi_size=roi_size, sw_batch_size=4, predictor=model, overlap=0.25)
        pred = (torch.sigmoid(logits)[0].cpu().numpy() >= 0.5)
        gt = yb[0].numpy() > 0.5

        wt_d, wt_i = compute_region_dice_iou(pred[0], gt[0])
        tc_d, _ = compute_region_dice_iou(pred[1], gt[1])
        et_d, _ = compute_region_dice_iou(pred[2], gt[2])
        d_wt.append(wt_d)
        d_tc.append(tc_d)
        d_et.append(et_d)
        ious.append(wt_i)

    return {
        "model": model_name,
        "n_volumes": int(len(d_wt)),
        "dice_wt": round(float(np.mean(d_wt)), 4),
        "dice_tc": round(float(np.mean(d_tc)), 4),
        "dice_et": round(float(np.mean(d_et)), 4),
        "mean_dice": round(float(np.mean([np.mean(d_wt), np.mean(d_tc), np.mean(d_et)])), 4),
        "iou_wt": round(float(np.mean(ious)), 4),
    }


def train_3d_model(
    name: str,
    model: nn.Module,
    tr_loader: DataLoader,
    va_loader: DataLoader,
    roi_size: Tuple[int, int, int],
    epochs: int,
    lr: float,
    device: torch.device,
    ckpt_path: Path,
) -> nn.Module:
    model.to(device)
    criterion = DiceCELoss(sigmoid=True)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(epochs, 1), eta_min=1e-5)
    use_amp = device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    best_dice = -1.0
    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    eval_every = max(1, epochs // 5)

    for ep in range(1, epochs + 1):
        model.train()
        loss_sum, seen = 0.0, 0
        for xb, yb in tr_loader:
            xb, yb = xb.to(device, non_blocking=True), yb.to(device, non_blocking=True)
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

        if ep % eval_every == 0 or ep == epochs:
            va_res = evaluate_3d_model(model, va_loader, roi_size, device, name)
            print(
                f"[{name}] Epoch {ep:02d}/{epochs:02d} | tr_loss={loss_sum / seen:.4f} | "
                f"val_MeanDice={va_res['mean_dice']:.4f} (WT={va_res['dice_wt']:.4f})"
            )
            if va_res["mean_dice"] > best_dice:
                best_dice = va_res["mean_dice"]
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    model.load_state_dict(best_state)
    torch.save({"state_dict": best_state}, ckpt_path)
    return model


@torch.no_grad()
def evaluate_medsam_on_flair_slices(df_test: pd.DataFrame, device: torch.device, max_vols: int = 20) -> Optional[Dict[str, Any]]:
    """Evaluate prebuilt MedSAM on central FLAIR tumor slice (Whole Tumor) for reference."""
    try:
        from transformers import SamModel, SamProcessor

        proc = SamProcessor.from_pretrained("wanglab/medsam-vit-base")
        sam = SamModel.from_pretrained("wanglab/medsam-vit-base").to(device).eval()
    except Exception as exc:
        print(f"[MedSAM skipped: {exc}]")
        return None

    dices, ious = [], []
    for _, row in df_test.iloc[:max_vols].iterrows():
        vol = nib.load(row["image_path"]).get_fdata()[:, :, :, 0]  # FLAIR channel
        gt_wt = nib.load(row["label_path"]).get_fdata() > 0
        z = int(np.argmax(gt_wt.sum(axis=(0, 1))))
        sl, gt = vol[:, :, z], gt_wt[:, :, z]
        if gt.sum() < 20:
            continue
        lo, hi = np.percentile(sl, 1), np.percentile(sl, 99)
        u8 = np.clip((sl - lo) / max(hi - lo, 1e-5) * 255.0, 0, 255).astype(np.uint8)
        pil = Image.fromarray(u8).convert("RGB")
        ys, xs = np.where(gt)
        box = [int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())]
        inp = proc(pil, input_boxes=[[box]], return_tensors="pt")
        inp = {k: v.to(device) if isinstance(v, torch.Tensor) else v for k, v in inp.items()}
        out = sam(**inp)
        masks = proc.image_processor.post_process_masks(
            out.pred_masks.cpu(), inp["original_sizes"].cpu(), inp["reshaped_input_sizes"].cpu()
        )
        pred = masks[0][0, 0].numpy() > 0.0
        d, i = compute_region_dice_iou(pred, gt)
        dices.append(d)
        ious.append(i)

    return {
        "model": "Prebuilt_MedSAM_2D_FLAIR_Box",
        "n_volumes": int(len(dices)),
        "dice_wt": round(float(np.mean(dices)), 4),
        "dice_tc": None,
        "dice_et": None,
        "mean_dice": round(float(np.mean(dices)), 4),
        "iou_wt": round(float(np.mean(ious)), 4),
    }


def generate_synthetic_brats(out_dir: Path, n_vols: int = 12, shape: Tuple[int, int, int] = (64, 64, 64), seed: int = 42) -> Path:
    rng = np.random.default_rng(seed)
    img_dir = out_dir / "imagesTr"
    lbl_dir = out_dir / "labelsTr"
    img_dir.mkdir(parents=True, exist_ok=True)
    lbl_dir.mkdir(parents=True, exist_ok=True)
    zz, yy, xx = np.mgrid[0 : shape[0], 0 : shape[1], 0 : shape[2]]
    for i in range(n_vols):
        cx, cy, cz = shape[0] // 2 + rng.integers(-6, 7), shape[1] // 2 + rng.integers(-6, 7), shape[2] // 2
        r2 = (xx - cx) ** 2 + (yy - cy) ** 2 + (zz - cz) ** 2
        lbl = np.zeros(shape, dtype=np.uint8)
        lbl[r2 <= 16**2] = 1
        lbl[r2 <= 10**2] = 2
        lbl[r2 <= 6**2] = 3
        vol = rng.normal(0.0, 0.3, size=(*shape, 4)).astype(np.float32)
        for c in range(4):
            vol[lbl > 0, c] += 1.5 + 0.4 * c
        nib.save(nib.Nifti1Image(vol, np.eye(4)), str(img_dir / f"BRATS_{i+1:03d}.nii.gz"))
        nib.save(nib.Nifti1Image(lbl, np.eye(4)), str(lbl_dir / f"BRATS_{i+1:03d}.nii.gz"))
    return out_dir


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--patch-size", type=int, default=96)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--synthetic-smoke", action="store_true")
    parser.add_argument("--skip-prebuilt", action="store_true")
    args = parser.parse_args()

    seed_everything(args.seed)
    root = Path(__file__).resolve().parent.parent
    models_dir = root / "models"
    reports_dir = root / "reports"
    models_dir.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)

    task_dir = (
        generate_synthetic_brats(root / "data" / "synthetic_brats", n_vols=12, shape=(64, 64, 64), seed=args.seed)
        if args.synthetic_smoke
        else resolve_or_download_brats_dir()
    )
    df_all = collect_brats_volumes(task_dir)
    tr_df, va_df, te_df = split_brats_patients(df_all, seed=args.seed)
    print(f"Task01_BrainTumour | Train={len(tr_df)} | Val={len(va_df)} | Test={len(te_df)} (0 patient overlap)")

    roi = (args.patch_size, args.patch_size, args.patch_size)
    tr_ds = BraTS3DPatchDataset(tr_df, patch_size=roi, is_train=True, seed=args.seed)
    va_ds = BraTS3DPatchDataset(va_df, patch_size=roi, is_train=False)
    te_ds = BraTS3DPatchDataset(te_df, patch_size=roi, is_train=False)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    pin = device.type == "cuda"
    gen = torch.Generator().manual_seed(args.seed)
    tr_loader = DataLoader(tr_ds, batch_size=args.batch_size, shuffle=True, num_workers=0, worker_init_fn=seed_worker, generator=gen, pin_memory=pin)
    va_loader = DataLoader(va_ds, batch_size=1, shuffle=False, num_workers=0, pin_memory=pin)
    te_loader = DataLoader(te_ds, batch_size=1, shuffle=False, num_workers=0, pin_memory=pin)

    segresnet = SegResNet(
        spatial_dims=3, init_filters=16, in_channels=4, out_channels=3, blocks_down=(1, 2, 2, 4), blocks_up=(1, 1, 1)
    )
    dynunet = DynUNet(
        spatial_dims=3,
        in_channels=4,
        out_channels=3,
        kernel_size=[[3, 3, 3], [3, 3, 3], [3, 3, 3], [3, 3, 3]],
        strides=[[1, 1, 1], [2, 2, 2], [2, 2, 2], [2, 2, 2]],
        upsample_kernel_size=[[2, 2, 2], [2, 2, 2], [2, 2, 2]],
        filters=[16, 32, 64, 128],
    )

    segresnet = train_3d_model("MONAI_SegResNet_3D", segresnet, tr_loader, va_loader, roi, args.epochs, 3e-4, device, models_dir / "brats_segresnet_3d.pt")
    dynunet = train_3d_model("MONAI_DynUNet_3D", dynunet, tr_loader, va_loader, roi, args.epochs, 3e-4, device, models_dir / "brats_dynunet_3d.pt")

    results = [
        evaluate_3d_model(segresnet, te_loader, roi, device, "MONAI_SegResNet_3D"),
        evaluate_3d_model(dynunet, te_loader, roi, device, "MONAI_DynUNet_3D"),
    ]
    if not args.skip_prebuilt:
        med_res = evaluate_medsam_on_flair_slices(te_df, device)
        if med_res is not None:
            results.append(med_res)

    res_df = pd.DataFrame(results)
    res_df.to_csv(reports_dir / "brats_3d_benchmark.csv", index=False)
    save_json({"total_volumes": len(df_all), "train": len(tr_df), "val": len(va_df), "test": len(te_df)}, reports_dir / "brats_split_summary.json")
    print("\n=== Untouched Test Set 3D Brain Tumour Benchmark ===")
    print(res_df.to_string(index=False))


if __name__ == "__main__":
    main()
