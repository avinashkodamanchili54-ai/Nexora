"""Radiographic 3-channel feature engineering (Raw + CLAHE + Sobel Edge)
with Train-only intensity normalization and Train-only augmentations.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple

import numpy as np
import pandas as pd
import torch
from PIL import Image
from scipy.ndimage import sobel
from torch.utils.data import Dataset

try:
    import cv2

    _HAS_CV2 = True
except ImportError:
    _HAS_CV2 = False


@dataclass
class TrainCXRIntensityScaler:
    """Fits raw grayscale mean & std strictly on Training CXR images."""

    mean_: float = 0.5
    std_: float = 0.25

    def fit(self, image_paths: list[str], img_size: int = 384) -> "TrainCXRIntensityScaler":
        means, sq_means = [], []
        for p in image_paths:
            with Image.open(p) as im:
                arr = np.asarray(im.convert("L").resize((img_size, img_size), Image.BILINEAR), dtype=np.float32) / 255.0
            means.append(float(arr.mean()))
            sq_means.append(float((arr ** 2).mean()))
        self.mean_ = float(np.mean(means))
        var = max(float(np.mean(sq_means)) - self.mean_ ** 2, 1e-6)
        self.std_ = float(np.sqrt(var))
        return self


def _apply_clahe(gray_u8: np.ndarray) -> np.ndarray:
    if _HAS_CV2:
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        return clahe.apply(gray_u8).astype(np.float32) / 255.0
    # Deterministic CDF histogram equalization fallback if cv2 is absent
    hist, _ = np.histogram(gray_u8.ravel(), bins=256, range=(0, 256))
    cdf = hist.cumsum().astype(np.float32)
    cdf_norm = cdf / max(cdf[-1], 1.0)
    return cdf_norm[gray_u8]


def build_3ch_radiograph(
    gray_u8: np.ndarray, raw_mean: float, raw_std: float, img_size: int = 384
) -> np.ndarray:
    """Create (3, H, W) tensor: [Raw_Norm, CLAHE_Norm, Sobel_Edge_Norm]."""
    if gray_u8.shape[:2] != (img_size, img_size):
        gray_u8 = np.asarray(
            Image.fromarray(gray_u8, mode="L").resize((img_size, img_size), Image.BILINEAR),
            dtype=np.uint8,
        )

    raw = gray_u8.astype(np.float32) / 255.0
    ch0 = (raw - raw_mean) / max(raw_std, 1e-4)

    clahe = _apply_clahe(gray_u8)
    ch1 = (clahe - 0.5) / 0.25

    sx = sobel(raw, axis=0)
    sy = sobel(raw, axis=1)
    edge = np.hypot(sx, sy).astype(np.float32)
    ch2 = (edge - float(edge.mean())) / max(float(edge.std()), 1e-4)

    return np.stack([ch0, ch1, ch2], axis=0).astype(np.float32)


class CXRSegmentationDataset(Dataset):
    """PyTorch Dataset returning (3, H, W) radiographic features + (1, H, W) binary lung mask."""

    def __init__(
        self,
        df: pd.DataFrame,
        scaler: TrainCXRIntensityScaler,
        img_size: int = 384,
        is_train: bool = False,
        seed: int = 42,
    ) -> None:
        self.image_paths = df["image_path"].tolist()
        self.mask_paths = df["mask_path"].tolist()
        self.scaler = scaler
        self.img_size = img_size
        self.is_train = is_train
        self.rng = np.random.default_rng(seed)

    def __len__(self) -> int:
        return len(self.image_paths)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        with Image.open(self.image_paths[idx]) as im:
            gray_u8 = np.asarray(
                im.convert("L").resize((self.img_size, self.img_size), Image.BILINEAR),
                dtype=np.uint8,
            )
        with Image.open(self.mask_paths[idx]) as m_im:
            msk = np.asarray(
                m_im.convert("L").resize((self.img_size, self.img_size), Image.NEAREST),
                dtype=np.uint8,
            )
        mask_f = (msk > 127).astype(np.float32)

        if self.is_train:
            # Horizontal flip (anatomically symmetric left/right lungs)
            if self.rng.random() < 0.5:
                gray_u8 = np.ascontiguousarray(gray_u8[:, ::-1])
                mask_f = np.ascontiguousarray(mask_f[:, ::-1])
            # Mild brightness/contrast jitter on raw radiograph
            if self.rng.random() < 0.5:
                alpha = float(self.rng.uniform(0.90, 1.10))
                beta = float(self.rng.uniform(-12.0, 12.0))
                gray_u8 = np.clip(gray_u8.astype(np.float32) * alpha + beta, 0, 255).astype(np.uint8)

        x_3ch = build_3ch_radiograph(gray_u8, self.scaler.mean_, self.scaler.std_, img_size=self.img_size)
        return torch.from_numpy(x_3ch), torch.from_numpy(mask_f[None, :, :])
