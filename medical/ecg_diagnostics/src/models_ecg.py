"""PyTorch 1D deep learning architectures for 12-lead ECG diagnostics
and cross-dataset transfer learning to 2-lead MIT-BIH arrhythmia beats.
"""

from __future__ import annotations

from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


class SEBlock1D(nn.Module):
    """Squeeze-and-Excitation channel attention across 1D ECG feature maps."""

    def __init__(self, channels: int, reduction: int = 8) -> None:
        super().__init__()
        hidden = max(channels // reduction, 8)
        self.fc1 = nn.Linear(channels, hidden)
        self.fc2 = nn.Linear(hidden, channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = x.mean(dim=-1)
        w = F.silu(self.fc1(w))
        w = torch.sigmoid(self.fc2(w)).unsqueeze(-1)
        return x * w


class ResBlock1D(nn.Module):
    """1D Residual block with BatchNorm, SiLU, Dropout, and SE channel attention."""

    def __init__(
        self,
        in_ch: int,
        out_ch: int,
        stride: int = 1,
        kernel_size: int = 7,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        pad = kernel_size // 2
        self.conv1 = nn.Conv1d(in_ch, out_ch, kernel_size, stride=stride, padding=pad, bias=False)
        self.bn1 = nn.BatchNorm1d(out_ch)
        self.drop = nn.Dropout(dropout)
        self.conv2 = nn.Conv1d(out_ch, out_ch, kernel_size, stride=1, padding=pad, bias=False)
        self.bn2 = nn.BatchNorm1d(out_ch)
        self.se = SEBlock1D(out_ch)

        if stride != 1 or in_ch != out_ch:
            self.shortcut = nn.Sequential(
                nn.Conv1d(in_ch, out_ch, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm1d(out_ch),
            )
        else:
            self.shortcut = nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = F.silu(self.bn1(self.conv1(x)))
        out = self.drop(out)
        out = self.bn2(self.conv2(out))
        out = self.se(out)
        return F.silu(out + self.shortcut(x))


class XResNet1D50_SE(nn.Module):
    """1D XResNet-style backbone with Squeeze-and-Excitation + optional tabular fusion."""

    def __init__(
        self,
        in_channels: int = 12,
        num_classes: int = 5,
        meta_dim: int = 0,
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv1d(in_channels, 32, kernel_size=7, stride=2, padding=3, bias=False),
            nn.BatchNorm1d(32),
            nn.SiLU(),
            nn.Conv1d(32, 64, kernel_size=5, stride=1, padding=2, bias=False),
            nn.BatchNorm1d(64),
            nn.SiLU(),
            nn.MaxPool1d(kernel_size=3, stride=2, padding=1),
        )
        self.stage1 = nn.Sequential(ResBlock1D(64, 64, stride=1, dropout=0.05), ResBlock1D(64, 64, stride=1, dropout=0.05))
        self.stage2 = nn.Sequential(ResBlock1D(64, 128, stride=2, dropout=0.1), ResBlock1D(128, 128, stride=1, dropout=0.1))
        self.stage3 = nn.Sequential(ResBlock1D(128, 256, stride=2, dropout=0.15), ResBlock1D(256, 256, stride=1, dropout=0.15))
        self.stage4 = nn.Sequential(ResBlock1D(256, 512, stride=2, dropout=0.2), ResBlock1D(512, 512, stride=1, dropout=0.2))

        self.wave_dim = 512 * 2  # avg + max pool
        self.meta_dim = meta_dim
        if meta_dim > 0:
            self.meta_mlp = nn.Sequential(
                nn.LayerNorm(meta_dim),
                nn.Linear(meta_dim, 64),
                nn.SiLU(),
                nn.Dropout(dropout),
            )
            head_in = self.wave_dim + 64
        else:
            self.meta_mlp = None
            head_in = self.wave_dim

        self.head = nn.Sequential(
            nn.LayerNorm(head_in),
            nn.Dropout(dropout),
            nn.Linear(head_in, 128),
            nn.SiLU(),
            nn.Dropout(dropout * 0.5),
            nn.Linear(128, num_classes),
        )

    def encode_waveform(self, x_wave: torch.Tensor) -> torch.Tensor:
        h = self.stem(x_wave)
        h = self.stage1(h)
        h = self.stage2(h)
        h = self.stage3(h)
        h = self.stage4(h)
        p_avg = h.mean(dim=-1)
        p_max = h.amax(dim=-1)
        return torch.cat([p_avg, p_max], dim=-1)

    def forward(self, x_wave: torch.Tensor, x_meta: Optional[torch.Tensor] = None) -> torch.Tensor:
        feat = self.encode_waveform(x_wave)
        if self.meta_mlp is not None:
            if x_meta is None:
                x_meta = torch.zeros(x_wave.size(0), self.meta_dim, device=x_wave.device, dtype=x_wave.dtype)
            feat = torch.cat([feat, self.meta_mlp(x_meta)], dim=-1)
        return self.head(feat)


class ECG_CNN_BiGRU_Attn(nn.Module):
    """Multi-scale 1D-CNN + BiGRU + Temporal Attention Pooling for ECG waveforms."""

    def __init__(
        self,
        in_channels: int = 12,
        num_classes: int = 5,
        meta_dim: int = 0,
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        self.b3 = nn.Conv1d(in_channels, 32, kernel_size=3, padding=1, bias=False)
        self.b7 = nn.Conv1d(in_channels, 32, kernel_size=7, padding=3, bias=False)
        self.b15 = nn.Conv1d(in_channels, 32, kernel_size=15, padding=7, bias=False)
        self.bn0 = nn.BatchNorm1d(96)
        self.pool0 = nn.MaxPool1d(2)

        self.res1 = ResBlock1D(96, 128, stride=2, kernel_size=5, dropout=0.1)
        self.res2 = ResBlock1D(128, 128, stride=2, kernel_size=5, dropout=0.1)

        self.gru = nn.GRU(
            input_size=128,
            hidden_size=128,
            num_layers=2,
            batch_first=True,
            bidirectional=True,
            dropout=0.15,
        )
        self.attn_proj = nn.Linear(256, 1)
        self.meta_dim = meta_dim
        if meta_dim > 0:
            self.meta_mlp = nn.Sequential(
                nn.LayerNorm(meta_dim),
                nn.Linear(meta_dim, 64),
                nn.SiLU(),
            )
            head_in = 256 + 64
        else:
            self.meta_mlp = None
            head_in = 256

        self.head = nn.Sequential(
            nn.LayerNorm(head_in),
            nn.Dropout(dropout),
            nn.Linear(head_in, 128),
            nn.SiLU(),
            nn.Linear(128, num_classes),
        )

    def forward(self, x_wave: torch.Tensor, x_meta: Optional[torch.Tensor] = None) -> torch.Tensor:
        h = torch.cat([self.b3(x_wave), self.b7(x_wave), self.b15(x_wave)], dim=1)
        h = self.pool0(F.silu(self.bn0(h)))
        h = self.res1(h)
        h = self.res2(h)
        seq = h.transpose(1, 2)  # (B, T', 128)
        gru_out, _ = self.gru(seq)  # (B, T', 256)
        attn_w = torch.softmax(self.attn_proj(gru_out), dim=1)
        ctx = (gru_out * attn_w).sum(dim=1)
        if self.meta_mlp is not None:
            if x_meta is None:
                x_meta = torch.zeros(x_wave.size(0), self.meta_dim, device=x_wave.device, dtype=x_wave.dtype)
            ctx = torch.cat([ctx, self.meta_mlp(x_meta)], dim=-1)
        return self.head(ctx)


class BeatTransferNet(nn.Module):
    """2-lead MIT-BIH beat classifier initialized optionally from PTB-XL XResNet1D50_SE."""

    def __init__(self, num_classes: int = 5, dropout: float = 0.2) -> None:
        super().__init__()
        self.lead_adapter = nn.Sequential(
            nn.Conv1d(2, 12, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm1d(12),
            nn.SiLU(),
        )
        self.backbone = XResNet1D50_SE(in_channels=12, num_classes=num_classes, meta_dim=0, dropout=dropout)

    def load_ptbxl_backbone(self, ptbxl_ckpt_path: str) -> None:
        ckpt = torch.load(ptbxl_ckpt_path, map_location="cpu", weights_only=True)
        sd = ckpt["state_dict"]
        backbone_sd = {
            k: v
            for k, v in sd.items()
            if k.startswith(("stem.", "stage1.", "stage2.", "stage3.", "stage4."))
        }
        self.backbone.load_state_dict(backbone_sd, strict=False)

    def set_backbone_trainable(self, trainable: bool) -> None:
        for name, param in self.backbone.named_parameters():
            if not name.startswith("head."):
                param.requires_grad = trainable

    def forward(self, x_2lead: torch.Tensor) -> torch.Tensor:
        x_12 = self.lead_adapter(x_2lead)
        return self.backbone(x_12)
