"""Branch-gate fusion and temporal attention layers with XAI weight extraction."""

from __future__ import annotations

import torch
from torch import nn


class DualBranchAttentionFusion(nn.Module):
    """Fuses Spatial and Temporal representations and applies Temporal Attention.

    Supports ablation mode ``use_attention=False`` by replacing learned gating and
    temporal attention with uniform pooling, while maintaining identical output
    signatures and returning interpretable attention weights.
    """

    def __init__(
        self,
        spatial_dim: int | None,
        temporal_dim: int,
        attention_dim: int = 64,
        dropout: float = 0.2,
        use_spatial: bool = True,
        use_attention: bool = True,
    ) -> None:
        super().__init__()
        self.use_spatial = bool(use_spatial and spatial_dim is not None)
        self.use_attention = bool(use_attention)
        self.model_dim = int(attention_dim)
        self.output_dim = self.model_dim * 2

        self.temporal_proj = nn.Sequential(
            nn.Linear(temporal_dim, self.model_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        if self.use_spatial:
            assert spatial_dim is not None
            self.spatial_proj = nn.Sequential(
                nn.Linear(spatial_dim, self.model_dim),
                nn.GELU(),
                nn.Dropout(dropout),
            )
            self.branch_gate = nn.Sequential(
                nn.Linear(self.model_dim * 2, self.model_dim),
                nn.Tanh(),
                nn.Linear(self.model_dim, 2),
            )
        else:
            self.spatial_proj = None
            self.branch_gate = None

        self.temporal_scorer = nn.Sequential(
            nn.Linear(self.model_dim, self.model_dim),
            nn.Tanh(),
            nn.Linear(self.model_dim, 1),
        )
        self.fused_norm = nn.LayerNorm(self.model_dim)

    def forward(
        self,
        h_temporal: torch.Tensor,
        h_spatial: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        """Fuse branch sequences and pool across time.

        Args:
            h_temporal: Temporal Bi-LSTM sequence ``(B, L, D_temp)``.
            h_spatial: Optional Spatial TCN sequence ``(B, L, D_spat)``.

        Returns:
            Tuple ``(fused_context, weights_dict)`` where:
            - ``fused_context`` has shape ``(B, 2 * attention_dim)``.
            - ``weights_dict['temporal_weights']`` has shape ``(B, L)``.
            - ``weights_dict['branch_weights']`` has shape ``(B, N_branches)``.
        """
        t_proj = self.temporal_proj(h_temporal)  # (B, L, D)
        bsz, seq_len, _ = t_proj.shape

        if self.use_spatial and self.spatial_proj is not None and h_spatial is not None:
            s_proj = self.spatial_proj(h_spatial)  # (B, L, D)
            if self.use_attention and self.branch_gate is not None:
                gate_logits = self.branch_gate(torch.cat([s_proj, t_proj], dim=-1))  # (B, L, 2)
                branch_step_weights = torch.softmax(gate_logits, dim=-1)
                fused_seq = (
                    branch_step_weights[:, :, 0:1] * s_proj
                    + branch_step_weights[:, :, 1:2] * t_proj
                )
                branch_weights = branch_step_weights.mean(dim=1)  # (B, 2): [spatial, temporal]
            else:
                fused_seq = 0.5 * (s_proj + t_proj)
                branch_weights = torch.full(
                    (bsz, 2), 0.5, dtype=t_proj.dtype, device=t_proj.device
                )
        else:
            fused_seq = t_proj
            branch_weights = torch.ones((bsz, 1), dtype=t_proj.dtype, device=t_proj.device)

        fused_seq = self.fused_norm(fused_seq)

        if self.use_attention:
            scores = self.temporal_scorer(fused_seq).squeeze(-1)  # (B, L)
            temporal_weights = torch.softmax(scores, dim=-1)  # (B, L)
        else:
            temporal_weights = torch.full(
                (bsz, seq_len), 1.0 / seq_len, dtype=fused_seq.dtype, device=fused_seq.device
            )

        context = torch.bmm(temporal_weights.unsqueeze(1), fused_seq).squeeze(1)  # (B, D)
        anchor_repr = fused_seq[:, -1, :]  # (B, D)
        combined = torch.cat([context, anchor_repr], dim=-1)  # (B, 2*D)

        return combined, {
            "temporal_weights": temporal_weights,
            "branch_weights": branch_weights,
        }
