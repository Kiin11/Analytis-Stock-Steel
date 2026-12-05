"""Spatial multivariate causal 1D-CNN / TCN branch for Dual-Branch Hybrid Net."""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn


class CausalTCNBlock(nn.Module):
    """Residual dilated causal 1D convolution block over the temporal axis.

    Left-pads the sequence by ``(kernel_size - 1) * dilation`` so every output
    time-step ``t`` depends exclusively on inputs ``<= t`` inside the window.
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int = 3,
        dilation: int = 1,
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        self.left_pad = (int(kernel_size) - 1) * int(dilation)
        self.conv1 = nn.Conv1d(
            in_channels,
            out_channels,
            kernel_size=int(kernel_size),
            dilation=int(dilation),
            padding=0,
        )
        self.norm1 = nn.BatchNorm1d(out_channels)
        self.conv2 = nn.Conv1d(
            out_channels,
            out_channels,
            kernel_size=int(kernel_size),
            dilation=int(dilation),
            padding=0,
        )
        self.norm2 = nn.BatchNorm1d(out_channels)
        self.act = nn.GELU()
        self.drop = nn.Dropout(dropout)
        self.residual = (
            nn.Conv1d(in_channels, out_channels, kernel_size=1)
            if in_channels != out_channels
            else nn.Identity()
        )

    def _causal_conv(self, x: torch.Tensor, conv: nn.Conv1d) -> torch.Tensor:
        if self.left_pad > 0:
            x = F.pad(x, (self.left_pad, 0))
        return conv(x)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass: ``x`` ``(B, C_in, L)`` -> ``(B, C_out, L)``."""
        h = self.drop(self.act(self.norm1(self._causal_conv(x, self.conv1))))
        h = self.drop(self.act(self.norm2(self._causal_conv(h, self.conv2))))
        return self.act(h + self.residual(x))


class SpatialCNNBranch(nn.Module):
    """Extracts local cross-feature & short-term spatial patterns from multivariate inputs.

    Input tensor shape: ``(B, L, F_multi)`` containing 15 technical indicators,
    sector peers (HSG, NKG, VNINDEX), and global macro factors.
    Output tensor shape: ``(B, L, num_filters)``.
    """

    def __init__(
        self,
        input_dim: int,
        num_filters: int = 64,
        kernel_size: int = 3,
        dilation_rates: tuple[int, ...] | list[int] = (1, 2),
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        self.output_dim = int(num_filters)
        self.input_proj = nn.Sequential(
            nn.LayerNorm(input_dim),
            nn.Linear(input_dim, self.output_dim),
            nn.GELU(),
        )
        blocks: list[nn.Module] = []
        for dilation in dilation_rates:
            blocks.append(
                CausalTCNBlock(
                    in_channels=self.output_dim,
                    out_channels=self.output_dim,
                    kernel_size=int(kernel_size),
                    dilation=int(dilation),
                    dropout=dropout,
                )
            )
        self.tcn = nn.Sequential(*blocks)
        self.out_norm = nn.LayerNorm(self.output_dim)

    def forward(self, x_spatial: torch.Tensor) -> torch.Tensor:
        """Encode multivariate window ``(B, L, F_multi)`` -> ``(B, L, num_filters)``."""
        h = self.input_proj(x_spatial)  # (B, L, D)
        h_tcn = self.tcn(h.transpose(1, 2)).transpose(1, 2)  # (B, L, D)
        return self.out_norm(h_tcn + h)
