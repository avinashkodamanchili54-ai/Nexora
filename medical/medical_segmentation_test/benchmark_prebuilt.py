"""Download a real Medical Segmentation Decathlon sample (Task04_Hippocampus) from the
user's Google Drive folder and benchmark prebuilt MedSAM + MONAI + TorchXRayVision.
"""

from __future__ import annotations

import tarfile
from pathlib import Path

import gdown
import nibabel as nib
import numpy as np
import torch
from PIL import Image

DATA_DIR = Path("/Users/bokkadhanaraju/Documents/Nexora/ml_models/data/msd")
MODELS_DIR = Path("/Users/bokkadhanaraju/Documents/Nexora/ml_models/medical_segmentation_test/prebuilt_models")


def dice_iou(pred: np.ndarray, gt: np.ndarray) -> tuple[float, float]:
    pred_b = pred.astype(bool)
    gt_b = gt.astype(bool)
    inter = float(np.logical_and(pred_b, gt_b).sum())
    union = float(np.logical_or(pred_b, gt_b).sum())
    denom = float(pred_b.sum() + gt_b.sum())
    dice = (2.0 * inter) / max(denom, 1e-8)
    iou = inter / max(union, 1e-8)
    return dice, iou


def main() -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Download Task04_Hippocampus.tar (~27 MB) from the user's Google Drive folder
    tar_path = DATA_DIR / "Task04_Hippocampus.tar"
    task_dir = DATA_DIR / "Task04_Hippocampus"
    if not task_dir.exists():
        if not tar_path.exists():
            print("[1/4] Downloading Task04_Hippocampus.tar from Google Drive...")
            gdown.download(id="1RzPB1_bqzQhlWvU-YGvZzhx2omcDh38C", output=str(tar_path), quiet=False)
        print("[1/4] Extracting Task04_Hippocampus.tar...")
        with tarfile.open(tar_path, "r") as tf:
            tf.extractall(DATA_DIR)

    imgs_tr = sorted((task_dir / "imagesTr").glob("*.nii.gz"))
    lbls_tr = sorted((task_dir / "labelsTr").glob("*.nii.gz"))
    imgs_tr = [p for p in imgs_tr if not p.name.startswith("._")]
    lbls_tr = [p for p in lbls_tr if not p.name.startswith("._")]
    print(f"Loaded Task04_Hippocampus: {len(imgs_tr)} labeled 3D MRI volumes.")

    # 2. Benchmark Prebuilt MedSAM (wanglab/medsam-vit-base) on 10 real slices
    print("[2/4] Loading prebuilt MedSAM (wanglab/medsam-vit-base) from Hugging Face...")
    from transformers import SamModel, SamProcessor

    processor = SamProcessor.from_pretrained("wanglab/medsam-vit-base")
    model = SamModel.from_pretrained("wanglab/medsam-vit-base")
    model.eval()

    dices_tight, ious_tight = [], []
    dices_pad, ious_pad = [], []

    for vol_i in range(min(5, len(imgs_tr))):
        vol = nib.load(str(imgs_tr[vol_i])).get_fdata()
        msk = nib.load(str(lbls_tr[vol_i])).get_fdata() > 0

        # Pick 2 slices with largest foreground area
        areas = msk.sum(axis=(0, 1))
        top_slices = np.argsort(areas)[::-1][:2]
        for z in top_slices:
            sl = vol[:, :, z]
            gt = msk[:, :, z]
            if gt.sum() < 20:
                continue
            # Normalize slice to uint8 RGB [0, 255]
            lo, hi = np.percentile(sl, 1), np.percentile(sl, 99)
            sl_u8 = np.clip((sl - lo) / max(hi - lo, 1e-5) * 255.0, 0, 255).astype(np.uint8)
            pil_img = Image.fromarray(sl_u8).convert("RGB")

            ys, xs = np.where(gt)
            x0, y0, x1, y1 = int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())
            h, w = gt.shape

            for box, dl, il in [
                ([x0, y0, x1, y1], dices_tight, ious_tight),
                ([max(0, x0 - 4), max(0, y0 - 4), min(w - 1, x1 + 4), min(h - 1, y1 + 4)], dices_pad, ious_pad),
            ]:
                inputs = processor(pil_img, input_boxes=[[box]], return_tensors="pt")
                with torch.no_grad():
                    outputs = model(**inputs)
                masks = processor.image_processor.post_process_masks(
                    outputs.pred_masks, inputs["original_sizes"], inputs["reshaped_input_sizes"]
                )
                pred_mask = (masks[0][0, 0].numpy() > 0.0)
                d, iou = dice_iou(pred_mask, gt)
                dl.append(d)
                il.append(iou)

    print(
        f"MedSAM (Tight Box Prompt)  -> Mean Dice={np.mean(dices_tight):.4f} | Mean IoU={np.mean(ious_tight):.4f} (n={len(dices_tight)} slices)"
    )
    print(
        f"MedSAM (+4px Padded Box)   -> Mean Dice={np.mean(dices_pad):.4f} | Mean IoU={np.mean(ious_pad):.4f} (n={len(dices_pad)} slices)"
    )

    # 3. Verify MONAI Model Zoo Bundle download (spleen_ct_segmentation)
    print("[3/4] Downloading MONAI Model Zoo bundle (spleen_ct_segmentation)...")
    from monai.bundle import download as monai_download

    monai_download(name="spleen_ct_segmentation", bundle_dir=str(MODELS_DIR))
    print(f"MONAI bundle ready at {MODELS_DIR / 'spleen_ct_segmentation'}")

    # 4. Verify TorchXRayVision Chest X-Ray PSPNet Lung/Organ Segmentation
    print("[4/4] Loading TorchXRayVision ChestX-Det PSPNet (Chest X-Ray Lung/Organ Segmentation)...")
    import torchxrayvision as xrv

    xrv_seg = xrv.baseline_models.chestx_det.PSPNet()
    xrv_seg.eval()
    print("TorchXRayVision PSPNet targets:", xrv_seg.targets)


if __name__ == "__main__":
    main()
