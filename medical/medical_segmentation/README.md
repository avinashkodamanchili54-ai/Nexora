# Medical Image Segmentation — Stage 1: 2D Chest X-Ray Lung Segmentation

Reproducible, leakage-safe lung segmentation pipeline comparing:
- **Zero-Shot Prebuilt Baselines:** `TorchXRayVision PSPNet` & `MedSAM` (`wanglab/medsam-vit-base`)
- **Two-Stage Transfer Learning:** `SMP U-Net (ResNet34 + scSE Attention)` & `SMP U-Net++ (ResNet34)` with `[Raw, CLAHE, Sobel]` 3-channel radiographic inputs.

## Quick Local Smoke Run
```bash
/Users/bokkadhanaraju/Documents/Nexora/ml_models/.venv/bin/python -m pytest tests/test_seg_cxr.py -v
/Users/bokkadhanaraju/Documents/Nexora/ml_models/.venv/bin/python src/train_cxr_seg.py --synthetic-smoke --skip-prebuilt --no-imagenet-weights --img-size 128 --epochs-stage1 1 --epochs-stage2 2
```
