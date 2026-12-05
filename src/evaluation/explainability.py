"""Explainable AI (XAI) module: Attention Weights & SHAP Attribution for Dual-Branch Net."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import shap
import torch
from torch import nn

from src.models.proposed.dual_branch_net import DualBranchDataset, DualBranchHybridNet
from src.utils.config import resolve_project_path
from src.utils.logger import get_logger
from src.utils.seed import set_global_seed

logger = get_logger(__name__)

FEATURE_GROUP_MAP: dict[str, str] = {
    "hrc_steel_price": "Steel Value Chain & Macro",
    "hrc_steel_log_return": "Steel Value Chain & Macro",
    "iron_ore_price": "Steel Value Chain & Macro",
    "iron_ore_log_return": "Steel Value Chain & Macro",
    "coking_coal_price": "Steel Value Chain & Macro",
    "coking_coal_log_return": "Steel Value Chain & Macro",
    "usdvnd_rate": "Steel Value Chain & Macro",
    "usdvnd_log_return": "Steel Value Chain & Macro",
    "dxy_index_lag1": "Steel Value Chain & Macro",
    "dxy_log_return": "Steel Value Chain & Macro",
    "hsg_close": "Sector Peers & VNINDEX",
    "hsg_volume": "Sector Peers & VNINDEX",
    "hsg_log_return": "Sector Peers & VNINDEX",
    "nkg_close": "Sector Peers & VNINDEX",
    "nkg_volume": "Sector Peers & VNINDEX",
    "nkg_log_return": "Sector Peers & VNINDEX",
    "vnindex_close": "Sector Peers & VNINDEX",
    "vnindex_volume": "Sector Peers & VNINDEX",
    "vnindex_log_return": "Sector Peers & VNINDEX",
    "hpg_open": "HPG Price & Volume",
    "hpg_high": "HPG Price & Volume",
    "hpg_low": "HPG Price & Volume",
    "hpg_close": "HPG Price & Volume",
    "hpg_volume": "HPG Price & Volume",
    "hpg_turnover": "HPG Price & Volume",
    "hpg_log_return": "HPG Price & Volume",
}

KEY_ECONOMIC_DRIVERS: list[str] = [
    "hrc_steel_price",
    "hrc_steel_log_return",
    "iron_ore_price",
    "iron_ore_log_return",
    "coking_coal_price",
    "rsi_14",
    "macd_line",
    "macd_hist",
    "atr_14",
    "hsg_close",
    "hsg_log_return",
    "nkg_close",
    "nkg_log_return",
    "vnindex_close",
    "usdvnd_rate",
    "dxy_index_lag1",
]


def _classify_feature_group(name: str) -> str:
    if name.startswith("vmd_"):
        return "VMD Temporal Modes"
    return FEATURE_GROUP_MAP.get(name, "Technical Indicators (HPG)")


class _DualBranchShapWrapper(nn.Module):
    """Differentiable wrapper accepting [x_spatial, x_temporal] concatenated on last dim.

    Exposes either full scaled prediction or the non-anchor directional residual
    ``head(fused_ctx)`` (which drives trading signal direction).
    """

    def __init__(
        self,
        model: DualBranchHybridNet,
        spatial_dim: int,
        price_idx: int,
        explain_residual: bool = True,
    ) -> None:
        super().__init__()
        self.model = model
        self.spatial_dim = int(spatial_dim)
        self.price_idx = int(price_idx)
        self.explain_residual = bool(explain_residual)

    def forward(self, x_combined: torch.Tensor) -> torch.Tensor:
        xs = x_combined[:, :, : self.spatial_dim]
        xt = x_combined[:, :, self.spatial_dim :]
        if self.explain_residual:
            h_spatial = (
                self.model.spatial_branch(xs) if self.model.spatial_branch is not None else None
            )
            h_temporal = self.model.temporal_branch(xt)
            fused_ctx, _ = self.model.fusion(h_temporal=h_temporal, h_spatial=h_spatial)
            return self.model.head(fused_ctx)
        anchor = xs[:, -1, self.price_idx]
        return self.model(xs, xt, anchor, return_weights=False)


@dataclass
class DualBranchShapResult:
    """Global and group-level SHAP feature attribution across Spatial and Temporal inputs."""

    feature_importance_df: pd.DataFrame
    group_importance_df: pd.DataFrame
    key_drivers_df: pd.DataFrame
    shap_values_3d: np.ndarray
    all_channel_names: list[str]
    lag_importance_df: pd.DataFrame


def load_proposed_checkpoint(
    checkpoint_path: str | Path = "experiments/proposed/saved_models/proposed_full_vmd_L10.pt",
    spatial_dim: int = 42,
    temporal_dim: int = 8,
    device: torch.device | None = None,
) -> DualBranchHybridNet:
    """Reconstruct and load weights for a persisted DualBranchHybridNet checkpoint."""
    ckpt_file = resolve_project_path(checkpoint_path)
    if not ckpt_file.exists():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_file}")

    dev = device or torch.device("cpu")
    payload = torch.load(ckpt_file, map_location=dev, weights_only=False)
    params = payload.get("proposed_params", {})

    model = DualBranchHybridNet(
        spatial_dim=int(spatial_dim),
        temporal_dim=int(temporal_dim),
        spatial_filters=int(params.get("spatial_cnn_filters", 96)),
        spatial_kernel_size=int(params.get("spatial_kernel_size", 3)),
        spatial_dilation_rates=list(params.get("spatial_dilation_rates", [1, 2])),
        temporal_hidden=int(params.get("temporal_lstm_hidden", 64)),
        temporal_layers=int(params.get("temporal_lstm_layers", 2)),
        attention_dim=int(params.get("attention_dim", 64)),
        pred_hidden_dim=int(params.get("prediction_hidden_dim", 64)),
        dropout=float(params.get("dropout", 0.2)),
        use_spatial=bool(payload.get("use_spatial", True)),
        use_attention=bool(payload.get("use_attention", True)),
        use_anchor_skip=bool(params.get("use_anchor_skip", True)),
    ).to(dev)
    model.load_state_dict(payload["state_dict"])
    model.eval()
    return model


def _build_temporal_channel_names(n_modes: int, total_temp_dim: int) -> list[str]:
    base = [f"vmd_imf_{i + 1}" for i in range(n_modes)]
    if total_temp_dim == n_modes * 2:
        vel = [f"vmd_vel_imf_{i + 1}" for i in range(n_modes)]
        return base + vel
    if total_temp_dim == n_modes:
        return base
    return [f"vmd_ch_{i + 1}" for i in range(total_temp_dim)]


def compute_dual_branch_shap_values(
    model: DualBranchHybridNet,
    dual_ds: DualBranchDataset,
    n_background: int = 80,
    n_explain: int = 120,
    explain_residual: bool = True,
    seed: int = 42,
) -> DualBranchShapResult:
    """Compute SHAP GradientExplainer attributions over Spatial + Temporal Dual-Branch inputs.

    Args:
        model: Trained :class:`DualBranchHybridNet` in eval mode.
        dual_ds: Aligned :class:`DualBranchDataset` providing train background & test windows.
        n_background: Number of deterministic training background windows.
        n_explain: Number of test windows to explain (evenly spaced across the test horizon).
        explain_residual: When ``True`` (recommended), explains ``head(fused_ctx)``
            which determines directional moves beyond the anchor price skip.
        seed: Random seed for reproducible SHAP sampling.

    Returns:
        :class:`DualBranchShapResult` containing per-feature, group, and lag attributions.
    """
    set_global_seed(seed)
    device = torch.device("cpu")
    model_cpu = model.to(device)
    model_cpu.eval()

    spatial_dim = dual_ds.X_spatial_train.shape[2]
    temporal_dim = dual_ds.X_temporal_train.shape[2]
    win_len = dual_ds.window_size
    price_idx = (
        dual_ds.spatial_features.index("hpg_close")
        if "hpg_close" in dual_ds.spatial_features
        else 0
    )

    bg_idx = np.linspace(0, len(dual_ds.X_spatial_train) - 1, min(n_background, len(dual_ds.X_spatial_train)), dtype=int)
    ex_idx = np.linspace(0, len(dual_ds.X_spatial_test) - 1, min(n_explain, len(dual_ds.X_spatial_test)), dtype=int)

    bg_comb = np.concatenate(
        [dual_ds.X_spatial_train[bg_idx], dual_ds.X_temporal_train[bg_idx]], axis=-1
    ).astype(np.float32)
    ex_comb = np.concatenate(
        [dual_ds.X_spatial_test[ex_idx], dual_ds.X_temporal_test[ex_idx]], axis=-1
    ).astype(np.float32)

    wrapper = _DualBranchShapWrapper(
        model=model_cpu,
        spatial_dim=spatial_dim,
        price_idx=price_idx,
        explain_residual=explain_residual,
    ).to(device)
    wrapper.eval()

    explainer = shap.GradientExplainer(wrapper, torch.from_numpy(bg_comb))
    raw_shap = explainer.shap_values(torch.from_numpy(ex_comb))
    if isinstance(raw_shap, list):
        raw_shap = raw_shap[0]
    shap_arr = np.asarray(raw_shap, dtype=np.float64)
    if shap_arr.ndim == 4 and shap_arr.shape[-1] == 1:
        shap_arr = shap_arr[..., 0]

    if not np.isfinite(shap_arr).all():
        raise ValueError("SHAP attribution produced NaN or Inf values.")

    temp_names = _build_temporal_channel_names(dual_ds.n_modes, temporal_dim)
    all_channels = list(dual_ds.spatial_features) + temp_names
    if shap_arr.shape[2] != len(all_channels):
        raise ValueError(
            f"SHAP channel count {shap_arr.shape[2]} != expected {len(all_channels)}."
        )

    abs_shap = np.abs(shap_arr)
    # Sum across time lags inside each window, then average across explained samples
    mean_abs_per_feature = abs_shap.sum(axis=1).mean(axis=0)
    mean_signed_per_feature = shap_arr.sum(axis=1).mean(axis=0)
    total_mass = float(mean_abs_per_feature.sum()) or 1.0

    feat_rows = []
    for idx, ch_name in enumerate(all_channels):
        feat_rows.append(
            {
                "feature": ch_name,
                "branch": "Spatial (1D-CNN/TCN)" if idx < spatial_dim else "Temporal (VMD Bi-LSTM)",
                "group": _classify_feature_group(ch_name),
                "mean_abs_shap": float(mean_abs_per_feature[idx]),
                "mean_signed_shap": float(mean_signed_per_feature[idx]),
                "importance_pct": float(mean_abs_per_feature[idx] / total_mass * 100.0),
            }
        )
    feat_df = (
        pd.DataFrame(feat_rows)
        .sort_values("mean_abs_shap", ascending=False)
        .reset_index(drop=True)
    )
    feat_df.insert(0, "rank", np.arange(1, len(feat_df) + 1))

    group_df = (
        feat_df.groupby("group", as_index=False)
        .agg(
            n_features=("feature", "count"),
            total_mean_abs_shap=("mean_abs_shap", "sum"),
            importance_pct=("importance_pct", "sum"),
        )
        .sort_values("importance_pct", ascending=False)
        .reset_index(drop=True)
    )

    key_df = feat_df[feat_df["feature"].isin(KEY_ECONOMIC_DRIVERS)].copy().reset_index(drop=True)

    lag_labels = [f"t-{win_len - 1 - i}" if i < win_len - 1 else "t" for i in range(win_len)]
    lag_abs = abs_shap.sum(axis=2).mean(axis=0)
    lag_df = pd.DataFrame(
        {
            "lag": lag_labels,
            "mean_abs_shap": lag_abs,
            "lag_share_pct": lag_abs / (float(lag_abs.sum()) or 1.0) * 100.0,
        }
    )

    return DualBranchShapResult(
        feature_importance_df=feat_df,
        group_importance_df=group_df,
        key_drivers_df=key_df,
        shap_values_3d=shap_arr,
        all_channel_names=all_channels,
        lag_importance_df=lag_df,
    )


def extract_attention_regime_profiles(
    regime_weights: dict[str, tuple[np.ndarray, np.ndarray]],
    window_size: int,
) -> pd.DataFrame:
    """Summarize temporal lag attention and branch fusion weights across market regimes."""
    lag_labels = [
        f"t-{window_size - 1 - i}" if i < window_size - 1 else "t" for i in range(window_size)
    ]
    rows: list[dict[str, Any]] = []
    for regime_name, (temp_w, branch_w) in regime_weights.items():
        if len(temp_w) == 0:
            continue
        mean_tw = temp_w.mean(axis=0)
        mean_bw = branch_w.mean(axis=0)
        row: dict[str, Any] = {
            "regime": regime_name,
            "n_samples": int(len(temp_w)),
            "spatial_gate_weight": float(mean_bw[0]),
            "temporal_gate_weight": float(mean_bw[1]) if branch_w.shape[1] > 1 else 0.0,
        }
        for lbl, val in zip(lag_labels, mean_tw):
            row[f"attn_{lbl}"] = float(val)
        rows.append(row)
    return pd.DataFrame(rows)
