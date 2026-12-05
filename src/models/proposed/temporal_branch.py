"""Temporal Bi-LSTM branch operating on causal WT/VMD decomposed price modes."""

from __future__ import annotations

import torch
from torch import nn


class TemporalBiLSTMBranch(nn.Module):
    """Learns long-range bidirectional dependencies inside each causal decomposed window.

    Input tensor shape: ``(B, L, C_temp)`` where ``C_temp`` corresponds to WT sub-bands
    or VMD IMFs (plus optional causal first-differences along the window), or raw scaled
    price channels when decomposition is disabled in ablation experiments.
    Output tensor shape: ``(B, L, 2 * hidden_size)``.
    """

    def __init__(
        self,
        input_dim: int,
        hidden_size: int = 64,
        num_layers: int = 2,
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        self.hidden_size = int(hidden_size)
        self.output_dim = self.hidden_size * 2

        self.input_proj = nn.Sequential(
            nn.LayerNorm(input_dim),
            nn.Linear(input_dim, self.hidden_size),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        rnn_dropout = dropout if int(num_layers) > 1 else 0.0
        self.bilstm = nn.LSTM(
            input_size=self.hidden_size,
            hidden_size=self.hidden_size,
            num_layers=int(num_layers),
            batch_first=True,
            dropout=rnn_dropout,
            bidirectional=True,
        )
        self.out_norm = nn.LayerNorm(self.output_dim)

    def forward(self, x_temporal: torch.Tensor) -> torch.Tensor:
        """Encode decomposed sequence ``(B, L, C_temp)`` -> ``(B, L, 2 * hidden_size)``."""
        embedded = self.input_proj(x_temporal)
        seq_out, _ = self.bilstm(embedded)
        return self.out_norm(seq_out)
