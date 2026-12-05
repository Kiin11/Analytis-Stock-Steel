"""Dual-Branch Hybrid Deep Learning Network, Dataset Alignment, and Ablation Runner."""

from __future__ import annotations

import copy
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from sklearn.preprocessing import MinMaxScaler, StandardScaler
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from src.evaluation.metrics import evaluate_hpg_forecast
from src.features.decomposition import get_or_create_decomposed_dataset
from src.features.splitter import inverse_transform_target
from src.models.baselines.dl_single import build_sequence_sliding_windows
from src.models.proposed.attention import DualBranchAttentionFusion
from src.models.proposed.spatial_branch import SpatialCNNBranch
from src.models.proposed.temporal_branch import TemporalBiLSTMBranch
from src.utils.logger import get_logger
from src.utils.seed import set_global_seed

logger = get_logger(__name__)


@dataclass
class DualBranchDataset:
    """Aligned dual-input dataset for Spatial (42-feature) and Temporal (WT/VMD) branches."""

    window_size: int
    decomp_method: str
    n_modes: int
    spatial_features: list[str]
    X_spatial_train: np.ndarray
    X_spatial_val: np.ndarray
    X_spatial_test: np.ndarray
    X_temporal_train: np.ndarray
    X_temporal_val: np.ndarray
    X_temporal_test: np.ndarray
    anchor_train_scaled: np.ndarray
    anchor_val_scaled: np.ndarray
    anchor_test_scaled: np.ndarray
    y_train_scaled: np.ndarray
    y_val_scaled: np.ndarray
    y_test_scaled: np.ndarray
    y_train_raw: np.ndarray
    y_val_raw: np.ndarray
    y_test_raw: np.ndarray
    train_current_close: np.ndarray
    val_current_close: np.ndarray
    test_current_close: np.ndarray
    train_dates: np.ndarray
    val_dates: np.ndarray
    test_dates: np.ndarray


@dataclass
class ProposedTrainingOutput:
    """Trained DualBranchHybridNet output, learning history, predictions, and XAI weights."""

    variant_name: str
    decomp_method: str
    window_size: int
    use_spatial: bool
    use_decomp: bool
    use_attention: bool
    model: DualBranchHybridNet
    best_epoch: int
    best_val_rmse: float
    elapsed_sec: float
    history_df: pd.DataFrame
    val_pred_vnd: np.ndarray
    test_pred_vnd: np.ndarray
    val_metrics: dict[str, float]
    test_metrics: dict[str, float]
    test_temporal_weights: np.ndarray
    test_branch_weights: np.ndarray


@dataclass
class ProposedExperimentResult:
    """Aggregated results for lookback/decomposition search and ablation study."""

    lookback_grid_df: pd.DataFrame
    ablation_val_df: pd.DataFrame
    ablation_test_df: pd.DataFrame
    training_history_df: pd.DataFrame
    val_predictions: dict[str, np.ndarray]
    test_predictions: dict[str, np.ndarray]
    trained_outputs: dict[str, ProposedTrainingOutput]
    best_lookback: int
    best_decomp_method: str


def _append_causal_velocity(tensor: np.ndarray) -> np.ndarray:
    """Concatenate causal within-window first-differences along the channel axis."""
    diff = np.zeros_like(tensor, dtype=np.float32)
    diff[:, 1:, :] = tensor[:, 1:, :] - tensor[:, :-1, :]
    return np.concatenate([tensor, diff], axis=-1).astype(np.float32, copy=False)


def build_dual_branch_dataset(
    split_artifacts: dict[str, Any],
    window_size: int = 20,
    decomp_method: str = "vmd",
    use_decomp: bool = True,
    include_velocity: bool = True,
    models_config_path: str | Path = "models_config.yaml",
    features_config_path: str | Path = "features_config.yaml",
) -> DualBranchDataset:
    """Construct aligned Spatial (multivariate) and Temporal (WT/VMD) tensors.

    Guarantees 1-to-1 date alignment between the multivariate window ``(N, L, 42)``
    and the pre-cached causal sliding-window decomposition ``(N, L, K)``.
    """
    metadata = split_artifacts["metadata"]
    feature_names = list(metadata["feature_names"])
    price_col = str(metadata.get("price_col", "hpg_close"))
    target_col = str(metadata.get("target_col", "target_next_close"))
    scaler_y = split_artifacts["scaler_y"]

    train_raw = split_artifacts["train_raw"]
    val_raw = split_artifacts["val_raw"]
    test_raw = split_artifacts["test_raw"]
    train_scaled = split_artifacts["train_scaled"]
    val_scaled = split_artifacts["val_scaled"]
    test_scaled = split_artifacts["test_scaled"]

    seq_ds = build_sequence_sliding_windows(
        X_train=train_scaled[feature_names].to_numpy(dtype=np.float32),
        X_val=val_scaled[feature_names].to_numpy(dtype=np.float32),
        X_test=test_scaled[feature_names].to_numpy(dtype=np.float32),
        y_train_scaled=train_scaled["target_next_close_scaled"].to_numpy(dtype=np.float32),
        y_val_scaled=val_scaled["target_next_close_scaled"].to_numpy(dtype=np.float32),
        y_test_scaled=test_scaled["target_next_close_scaled"].to_numpy(dtype=np.float32),
        train_df=train_raw,
        val_df=val_raw,
        test_df=test_raw,
        scaler_y=scaler_y,
        base_feature_names=feature_names,
        window_size=int(window_size),
        price_col=price_col,
        target_col=target_col,
    )

    method_key = decomp_method.strip().lower()
    if use_decomp and method_key in {"wt", "vmd"}:
        decomp_ds = get_or_create_decomposed_dataset(
            method=method_key,
            window_size=int(window_size),
            models_config_path=models_config_path,
            features_config_path=features_config_path,
            force_recompute=False,
        )
        if not np.array_equal(seq_ds.train_dates, decomp_ds.train_dates):
            raise AssertionError("Train date mismatch between Spatial and Decomposed tensors.")
        if not np.array_equal(seq_ds.val_dates, decomp_ds.val_dates):
            raise AssertionError("Validation date mismatch between Spatial and Decomposed tensors.")
        if not np.array_equal(seq_ds.test_dates, decomp_ds.test_dates):
            raise AssertionError("Test date mismatch between Spatial and Decomposed tensors.")

        x_temp_tr = decomp_ds.X_train.astype(np.float32, copy=False)
        x_temp_va = decomp_ds.X_val.astype(np.float32, copy=False)
        x_temp_te = decomp_ds.X_test.astype(np.float32, copy=False)
        n_modes = int(decomp_ds.n_modes)
    else:
        method_key = "none"
        price_idx = feature_names.index(price_col) if price_col in feature_names else 0
        x_temp_tr = seq_ds.X_train[:, :, price_idx : price_idx + 1]
        x_temp_va = seq_ds.X_val[:, :, price_idx : price_idx + 1]
        x_temp_te = seq_ds.X_test[:, :, price_idx : price_idx + 1]
        n_modes = 1

    if include_velocity:
        x_temp_tr = _append_causal_velocity(x_temp_tr)
        x_temp_va = _append_causal_velocity(x_temp_va)
        x_temp_te = _append_causal_velocity(x_temp_te)

    return DualBranchDataset(
        window_size=int(window_size),
        decomp_method=method_key,
        n_modes=n_modes,
        spatial_features=feature_names,
        X_spatial_train=seq_ds.X_train,
        X_spatial_val=seq_ds.X_val,
        X_spatial_test=seq_ds.X_test,
        X_temporal_train=x_temp_tr,
        X_temporal_val=x_temp_va,
        X_temporal_test=x_temp_te,
        anchor_train_scaled=seq_ds.anchor_train_scaled,
        anchor_val_scaled=seq_ds.anchor_val_scaled,
        anchor_test_scaled=seq_ds.anchor_test_scaled,
        y_train_scaled=seq_ds.y_train_scaled,
        y_val_scaled=seq_ds.y_val_scaled,
        y_test_scaled=seq_ds.y_test_scaled,
        y_train_raw=seq_ds.y_train_raw,
        y_val_raw=seq_ds.y_val_raw,
        y_test_raw=seq_ds.y_test_raw,
        train_current_close=seq_ds.train_current_close,
        val_current_close=seq_ds.val_current_close,
        test_current_close=seq_ds.test_current_close,
        train_dates=seq_ds.train_dates,
        val_dates=seq_ds.val_dates,
        test_dates=seq_ds.test_dates,
    )


class DualBranchHybridNet(nn.Module):
    """Proposed Dual-Branch Hybrid Net: Spatial 1D-CNN/TCN + Temporal Bi-LSTM + Attention.

    Supports ablation flags ``use_spatial`` and ``use_attention`` directly without
    duplicating code, and exposes ``return_weights=True`` for XAI interpretability.
    """

    def __init__(
        self,
        spatial_dim: int,
        temporal_dim: int,
        spatial_filters: int = 64,
        spatial_kernel_size: int = 3,
        spatial_dilation_rates: list[int] | tuple[int, ...] = (1, 2),
        temporal_hidden: int = 64,
        temporal_layers: int = 2,
        attention_dim: int = 64,
        pred_hidden_dim: int = 64,
        dropout: float = 0.2,
        use_spatial: bool = True,
        use_attention: bool = True,
        use_anchor_skip: bool = True,
    ) -> None:
        super().__init__()
        self.use_spatial = bool(use_spatial)
        self.use_attention = bool(use_attention)
        self.use_anchor_skip = bool(use_anchor_skip)

        if self.use_spatial:
            self.spatial_branch: SpatialCNNBranch | None = SpatialCNNBranch(
                input_dim=spatial_dim,
                num_filters=spatial_filters,
                kernel_size=spatial_kernel_size,
                dilation_rates=spatial_dilation_rates,
                dropout=dropout,
            )
            spatial_out_dim: int | None = self.spatial_branch.output_dim
        else:
            self.spatial_branch = None
            spatial_out_dim = None

        self.temporal_branch = TemporalBiLSTMBranch(
            input_dim=temporal_dim,
            hidden_size=temporal_hidden,
            num_layers=temporal_layers,
            dropout=dropout,
        )
        self.fusion = DualBranchAttentionFusion(
            spatial_dim=spatial_out_dim,
            temporal_dim=self.temporal_branch.output_dim,
            attention_dim=attention_dim,
            dropout=dropout,
            use_spatial=self.use_spatial,
            use_attention=self.use_attention,
        )
        self.head = nn.Sequential(
            nn.LayerNorm(self.fusion.output_dim),
            nn.Linear(self.fusion.output_dim, int(pred_hidden_dim)),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(int(pred_hidden_dim), 1),
        )

    def forward(
        self,
        x_spatial: torch.Tensor,
        x_temporal: torch.Tensor,
        anchor_close_scaled: torch.Tensor | None = None,
        return_weights: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, dict[str, torch.Tensor]]:
        """Forward pass through Spatial, Temporal, and Attention Fusion modules.

        Args:
            x_spatial: Multivariate tensor ``(B, L, F_multi)``.
            x_temporal: Decomposed modes tensor ``(B, L, C_temp)``.
            anchor_close_scaled: Optional current scaled close ``(B,)`` for residual skip.
            return_weights: When ``True``, returns ``(pred, attention_weights_dict)``.

        Returns:
            Scaled next-day price prediction ``(B, 1)``, or tuple with attention dict.
        """
        h_spatial = self.spatial_branch(x_spatial) if self.spatial_branch is not None else None
        h_temporal = self.temporal_branch(x_temporal)
        fused_ctx, attn_weights = self.fusion(h_temporal=h_temporal, h_spatial=h_spatial)
        out = self.head(fused_ctx)
        if self.use_anchor_skip and anchor_close_scaled is not None:
            out = anchor_close_scaled.view(-1, 1) + out

        if return_weights:
            return out, attn_weights
        return out


@torch.no_grad()
def _predict_dual_branch(
    model: DualBranchHybridNet,
    x_spatial: np.ndarray,
    x_temporal: np.ndarray,
    anchor_scaled: np.ndarray,
    batch_size: int,
    device: torch.device,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Run batched inference returning scaled predictions and XAI attention weights."""
    model.eval()
    preds: list[np.ndarray] = []
    temp_w_list: list[np.ndarray] = []
    branch_w_list: list[np.ndarray] = []

    n_samples = len(x_spatial)
    for start in range(0, n_samples, batch_size):
        xs = torch.from_numpy(x_spatial[start : start + batch_size]).to(device)
        xt = torch.from_numpy(x_temporal[start : start + batch_size]).to(device)
        ab = torch.from_numpy(anchor_scaled[start : start + batch_size]).to(device)
        out, weights = model(xs, xt, ab, return_weights=True)
        preds.append(out.squeeze(-1).cpu().numpy())
        temp_w_list.append(weights["temporal_weights"].cpu().numpy())
        branch_w_list.append(weights["branch_weights"].cpu().numpy())

    return (
        np.concatenate(preds, axis=0).astype(np.float64),
        np.concatenate(temp_w_list, axis=0).astype(np.float32),
        np.concatenate(branch_w_list, axis=0).astype(np.float32),
    )


def train_dual_branch_model(
    variant_name: str,
    dual_ds: DualBranchDataset,
    scaler_y: MinMaxScaler | StandardScaler,
    proposed_cfg: dict[str, Any],
    use_spatial: bool = True,
    use_decomp: bool = True,
    use_attention: bool = True,
    direction_threshold: float = 0.005,
    seed: int = 42,
    device: torch.device | None = None,
) -> ProposedTrainingOutput:
    """Train a DualBranchHybridNet variant on Train, early-stop on Val RMSE, test on Test."""
    set_global_seed(seed)
    dev = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")

    batch_size = int(proposed_cfg.get("batch_size", 32))
    max_epochs = int(proposed_cfg.get("max_epochs", 60))
    patience = int(proposed_cfg.get("early_stopping_patience", 12))
    lr = float(proposed_cfg.get("learning_rate", 0.001))
    weight_decay = float(proposed_cfg.get("weight_decay", 0.0001))
    grad_clip = float(proposed_cfg.get("grad_clip_norm", 1.0))
    dir_weight = float(proposed_cfg.get("direction_loss_weight", 0.05))
    loss_type = str(proposed_cfg.get("loss_type", "huber")).strip().lower()
    huber_delta = float(proposed_cfg.get("huber_delta", 0.02))

    criterion: nn.Module = (
        nn.MSELoss() if loss_type == "mse" else nn.HuberLoss(delta=huber_delta)
    )

    model = DualBranchHybridNet(
        spatial_dim=dual_ds.X_spatial_train.shape[2],
        temporal_dim=dual_ds.X_temporal_train.shape[2],
        spatial_filters=int(proposed_cfg.get("spatial_cnn_filters", 64)),
        spatial_kernel_size=int(proposed_cfg.get("spatial_kernel_size", 3)),
        spatial_dilation_rates=list(proposed_cfg.get("spatial_dilation_rates", [1, 2])),
        temporal_hidden=int(proposed_cfg.get("temporal_lstm_hidden", 64)),
        temporal_layers=int(proposed_cfg.get("temporal_lstm_layers", 2)),
        attention_dim=int(proposed_cfg.get("attention_dim", 64)),
        pred_hidden_dim=int(proposed_cfg.get("prediction_hidden_dim", 64)),
        dropout=float(proposed_cfg.get("dropout", 0.2)),
        use_spatial=use_spatial,
        use_attention=use_attention,
        use_anchor_skip=bool(proposed_cfg.get("use_anchor_skip", True)),
    ).to(dev)

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=max(2, patience // 3)
    )

    train_ds = TensorDataset(
        torch.from_numpy(dual_ds.X_spatial_train),
        torch.from_numpy(dual_ds.X_temporal_train),
        torch.from_numpy(dual_ds.anchor_train_scaled),
        torch.from_numpy(dual_ds.y_train_scaled),
    )
    gen = torch.Generator()
    gen.manual_seed(seed)
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, generator=gen)

    best_val_rmse = float("inf")
    best_epoch = 1
    best_state = copy.deepcopy(model.state_dict())
    no_improve = 0
    history_rows: list[dict[str, Any]] = []

    t0 = time.perf_counter()
    for epoch in range(1, max_epochs + 1):
        model.train()
        loss_sum = 0.0
        n_seen = 0
        for xs, xt, ab, yb in train_loader:
            xs = xs.to(dev)
            xt = xt.to(dev)
            ab = ab.to(dev)
            yb = yb.to(dev).view(-1, 1)

            optimizer.zero_grad(set_to_none=True)
            pred = model(xs, xt, ab, return_weights=False)
            reg_loss = criterion(pred, yb)

            if dir_weight > 0.0:
                anchor_col = ab.view(-1, 1)
                dir_hinge = torch.mean(torch.relu(-(pred - anchor_col) * (yb - anchor_col)))
                loss = reg_loss + dir_weight * dir_hinge
            else:
                loss = reg_loss

            loss.backward()
            if grad_clip > 0.0:
                nn.utils.clip_grad_norm_(model.parameters(), max_norm=grad_clip)
            optimizer.step()

            bs = len(xs)
            loss_sum += float(loss.item()) * bs
            n_seen += bs

        train_loss = loss_sum / max(1, n_seen)
        val_pred_s, _, _ = _predict_dual_branch(
            model,
            dual_ds.X_spatial_val,
            dual_ds.X_temporal_val,
            dual_ds.anchor_val_scaled,
            batch_size=batch_size,
            device=dev,
        )
        with torch.no_grad():
            val_loss = float(
                criterion(
                    torch.from_numpy(val_pred_s.astype(np.float32)).view(-1, 1),
                    torch.from_numpy(dual_ds.y_val_scaled).view(-1, 1),
                ).item()
            )

        val_pred_vnd = inverse_transform_target(scaler_y, val_pred_s)
        val_rmse = float(np.sqrt(np.mean((dual_ds.y_val_raw - val_pred_vnd) ** 2)))
        scheduler.step(val_rmse)

        history_rows.append(
            {
                "variant": variant_name,
                "decomp_method": dual_ds.decomp_method,
                "window_size": dual_ds.window_size,
                "epoch": epoch,
                "train_loss": train_loss,
                "val_loss": val_loss,
                "val_rmse_vnd": val_rmse,
                "lr": float(optimizer.param_groups[0]["lr"]),
            }
        )

        if val_rmse < best_val_rmse - 1e-6:
            best_val_rmse = val_rmse
            best_epoch = epoch
            best_state = copy.deepcopy(model.state_dict())
            no_improve = 0
        else:
            no_improve += 1
            if no_improve >= patience:
                break

    elapsed_sec = time.perf_counter() - t0
    model.load_state_dict(best_state)

    val_pred_s_best, _, _ = _predict_dual_branch(
        model,
        dual_ds.X_spatial_val,
        dual_ds.X_temporal_val,
        dual_ds.anchor_val_scaled,
        batch_size=batch_size,
        device=dev,
    )
    test_pred_s_best, test_temp_w, test_branch_w = _predict_dual_branch(
        model,
        dual_ds.X_spatial_test,
        dual_ds.X_temporal_test,
        dual_ds.anchor_test_scaled,
        batch_size=batch_size,
        device=dev,
    )

    val_pred_vnd = inverse_transform_target(scaler_y, val_pred_s_best)
    test_pred_vnd = inverse_transform_target(scaler_y, test_pred_s_best)

    val_metrics = evaluate_hpg_forecast(
        dual_ds.val_current_close, dual_ds.y_val_raw, val_pred_vnd, threshold=direction_threshold
    )
    test_metrics = evaluate_hpg_forecast(
        dual_ds.test_current_close, dual_ds.y_test_raw, test_pred_vnd, threshold=direction_threshold
    )

    return ProposedTrainingOutput(
        variant_name=variant_name,
        decomp_method=dual_ds.decomp_method,
        window_size=dual_ds.window_size,
        use_spatial=use_spatial,
        use_decomp=use_decomp,
        use_attention=use_attention,
        model=model.cpu(),
        best_epoch=best_epoch,
        best_val_rmse=best_val_rmse,
        elapsed_sec=float(elapsed_sec),
        history_df=pd.DataFrame(history_rows),
        val_pred_vnd=val_pred_vnd,
        test_pred_vnd=test_pred_vnd,
        val_metrics=val_metrics,
        test_metrics=test_metrics,
        test_temporal_weights=test_temp_w,
        test_branch_weights=test_branch_w,
    )


def run_proposed_and_ablation_experiments(
    split_artifacts: dict[str, Any],
    models_cfg: dict[str, Any],
    models_config_path: str | Path = "models_config.yaml",
    features_config_path: str | Path = "features_config.yaml",
    seed: int = 42,
    fixed_lookback: int | None = None,
) -> ProposedExperimentResult:
    """Run Task T3.3/T3.6 lookback/decomposition search and mandatory Ablation Study."""
    proposed_cfg = models_cfg["proposed_dual_branch"]
    eval_cfg = models_cfg.get("baselines", {}).get("evaluation", {})
    threshold = float(eval_cfg.get("direction_threshold", 0.005))
    scaler_y = split_artifacts["scaler_y"]

    decomp_methods = [str(m).lower() for m in proposed_cfg.get("decomp_methods", ["wt", "vmd"])]
    lookback_windows = (
        [int(fixed_lookback)]
        if fixed_lookback is not None
        else [int(w) for w in proposed_cfg.get("lookback_windows", [10, 20, 60])]
    )
    include_velocity = bool(proposed_cfg.get("include_decomp_velocity", True))

    # 1. Search (decomp_method, L) strictly on Validation RMSE (Zero Test Leakage)
    grid_rows: list[dict[str, Any]] = []
    cached_full_runs: dict[tuple[str, int], ProposedTrainingOutput] = {}

    for method in decomp_methods:
        for win_len in lookback_windows:
            dual_ds = build_dual_branch_dataset(
                split_artifacts=split_artifacts,
                window_size=win_len,
                decomp_method=method,
                use_decomp=True,
                include_velocity=include_velocity,
                models_config_path=models_config_path,
                features_config_path=features_config_path,
            )
            variant_tag = f"Proposed_Full_{method.upper()}"
            out = train_dual_branch_model(
                variant_name=variant_tag,
                dual_ds=dual_ds,
                scaler_y=scaler_y,
                proposed_cfg=proposed_cfg,
                use_spatial=True,
                use_decomp=True,
                use_attention=True,
                direction_threshold=threshold,
                seed=seed,
            )
            cached_full_runs[(method, win_len)] = out
            grid_rows.append(
                {
                    "decomp_method": method.upper(),
                    "window_size": win_len,
                    "best_epoch": out.best_epoch,
                    "elapsed_sec": out.elapsed_sec,
                    "val_rmse": out.val_metrics["rmse"],
                    "val_mae": out.val_metrics["mae"],
                    "val_mape": out.val_metrics["mape"],
                    "val_r2": out.val_metrics["r2"],
                    "val_da_3class": out.val_metrics["da_3class"],
                    "val_da_binary": out.val_metrics["da_binary"],
                    "val_f1_macro": out.val_metrics["f1_macro"],
                    "val_mcc": out.val_metrics["mcc"],
                }
            )
            logger.info(
                "Grid %-4s | L=%2d | Epoch=%2d | Val_RMSE=%7.2f | Test_RMSE=%7.2f | DA_bin=%.3f | %.2fs",
                method.upper(),
                win_len,
                out.best_epoch,
                out.val_metrics["rmse"],
                out.test_metrics["rmse"],
                out.test_metrics["da_binary"],
                out.elapsed_sec,
            )

    lookback_grid_df = (
        pd.DataFrame(grid_rows).sort_values("val_rmse", ascending=True).reset_index(drop=True)
    )
    best_method = str(lookback_grid_df.iloc[0]["decomp_method"]).lower()
    best_L = int(lookback_grid_df.iloc[0]["window_size"])
    logger.info(
        "Selected optimal Proposed configuration on Validation: %s (L*=%d, Val_RMSE=%.2f VND)",
        best_method.upper(),
        best_L,
        lookback_grid_df.iloc[0]["val_rmse"],
    )

    # 2. Run Ablation Study at the Validation-selected optimal lookback L*
    ablation_specs = proposed_cfg.get(
        "ablation_variants",
        [
            {"name": "Proposed_Full_VMD", "decomp_method": "vmd", "use_spatial": True, "use_decomp": True, "use_attention": True},
            {"name": "Proposed_Full_WT", "decomp_method": "wt", "use_spatial": True, "use_decomp": True, "use_attention": True},
            {"name": "Ablation_wo_Attention", "decomp_method": best_method, "use_spatial": True, "use_decomp": True, "use_attention": False},
            {"name": "Ablation_wo_Spatial", "decomp_method": best_method, "use_spatial": False, "use_decomp": True, "use_attention": True},
            {"name": "Ablation_wo_Decomposition", "decomp_method": "none", "use_spatial": True, "use_decomp": False, "use_attention": True},
        ],
    )

    val_rows: list[dict[str, Any]] = []
    test_rows: list[dict[str, Any]] = []
    history_frames: list[pd.DataFrame] = []
    val_preds: dict[str, np.ndarray] = {}
    test_preds: dict[str, np.ndarray] = {}
    trained_outputs: dict[str, ProposedTrainingOutput] = {}

    for spec in ablation_specs:
        v_name = str(spec["name"])
        use_spatial = bool(spec.get("use_spatial", True))
        use_decomp = bool(spec.get("use_decomp", True))
        use_attention = bool(spec.get("use_attention", True))
        raw_method = str(spec.get("decomp_method", best_method)).lower()

        # For ablation variants dropping Spatial or Attention, evaluate on the Val-winning decomp method
        if v_name.startswith("Ablation_") and use_decomp:
            eff_method = best_method
        else:
            eff_method = raw_method if use_decomp else "none"

        if use_spatial and use_decomp and use_attention and (eff_method, best_L) in cached_full_runs:
            out = copy.copy(cached_full_runs[(eff_method, best_L)])
            out.variant_name = v_name
        else:
            dual_ds = build_dual_branch_dataset(
                split_artifacts=split_artifacts,
                window_size=best_L,
                decomp_method=eff_method,
                use_decomp=use_decomp,
                include_velocity=include_velocity,
                models_config_path=models_config_path,
                features_config_path=features_config_path,
            )
            out = train_dual_branch_model(
                variant_name=v_name,
                dual_ds=dual_ds,
                scaler_y=scaler_y,
                proposed_cfg=proposed_cfg,
                use_spatial=use_spatial,
                use_decomp=use_decomp,
                use_attention=use_attention,
                direction_threshold=threshold,
                seed=seed,
            )

        trained_outputs[v_name] = out
        val_preds[v_name] = out.val_pred_vnd
        test_preds[v_name] = out.test_pred_vnd

        hist = out.history_df.copy()
        hist["variant"] = v_name
        history_frames.append(hist)

        family = "Proposed" if v_name.startswith("Proposed_") else "Ablation"
        order_desc = (
            f"L={best_L}, {eff_method.upper()}, epoch={out.best_epoch}, "
            f"S={int(use_spatial)}/D={int(use_decomp)}/A={int(use_attention)}"
        )
        val_rows.append(
            {
                "model": v_name,
                "family": family,
                "order": order_desc,
                "elapsed_sec": out.elapsed_sec,
                **out.val_metrics,
            }
        )
        test_rows.append(
            {
                "model": v_name,
                "family": family,
                "order": order_desc,
                "elapsed_sec": out.elapsed_sec,
                **out.test_metrics,
            }
        )
        logger.info(
            "%-26s | Val_RMSE=%7.2f | Test_RMSE=%7.2f | DA3=%.3f | DA_bin=%.3f | MCC=%.3f",
            v_name,
            out.val_metrics["rmse"],
            out.test_metrics["rmse"],
            out.test_metrics["da_3class"],
            out.test_metrics["da_binary"],
            out.test_metrics["mcc"],
        )

    return ProposedExperimentResult(
        lookback_grid_df=lookback_grid_df,
        ablation_val_df=pd.DataFrame(val_rows).sort_values("rmse", ascending=True).reset_index(drop=True),
        ablation_test_df=pd.DataFrame(test_rows).sort_values("rmse", ascending=True).reset_index(drop=True),
        training_history_df=pd.concat(history_frames, axis=0, ignore_index=True),
        val_predictions=val_preds,
        test_predictions=test_preds,
        trained_outputs=trained_outputs,
        best_lookback=best_L,
        best_decomp_method=best_method,
    )
