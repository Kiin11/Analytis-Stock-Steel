"""Single Deep Learning baselines (Vanilla LSTM, Bi-LSTM, GRU, 1D-CNN) for Task T3.2."""

from __future__ import annotations

import copy
import time
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.preprocessing import MinMaxScaler, StandardScaler
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from src.evaluation.metrics import evaluate_hpg_forecast
from src.features.splitter import inverse_transform_target
from src.utils.logger import get_logger
from src.utils.seed import set_global_seed

logger = get_logger(__name__)


@dataclass
class SequenceWindowDataset:
    """3D causal sliding-window sequence tensors aligned across Train, Val, and Test."""

    window_size: int
    feature_names: list[str]
    X_train: np.ndarray
    X_val: np.ndarray
    X_test: np.ndarray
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
class DLTrainingOutput:
    """Trained PyTorch model state, learning curve history, and split predictions."""

    arch_name: str
    window_size: int
    model: nn.Module
    best_epoch: int
    best_val_rmse: float
    elapsed_sec: float
    history_df: pd.DataFrame
    val_pred_vnd: np.ndarray
    test_pred_vnd: np.ndarray
    val_metrics: dict[str, float]
    test_metrics: dict[str, float]


@dataclass
class DLBaselineResult:
    """Aggregated results across all Single Deep Learning baseline architectures."""

    lookback_grid_df: pd.DataFrame
    val_metrics_df: pd.DataFrame
    test_metrics_df: pd.DataFrame
    training_history_df: pd.DataFrame
    val_predictions: dict[str, np.ndarray]
    test_predictions: dict[str, np.ndarray]
    best_lookbacks: dict[str, int]
    best_models: dict[str, nn.Module]
    best_epochs: dict[str, int]


def build_sequence_sliding_windows(
    X_train: np.ndarray,
    X_val: np.ndarray,
    X_test: np.ndarray,
    y_train_scaled: np.ndarray,
    y_val_scaled: np.ndarray,
    y_test_scaled: np.ndarray,
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    scaler_y: MinMaxScaler | StandardScaler,
    base_feature_names: list[str],
    window_size: int = 20,
    price_col: str = "hpg_close",
    target_col: str = "target_next_close",
) -> SequenceWindowDataset:
    """Build strictly causal 3D sequence tensors ``(N, L, F)`` across Train/Val/Test.

    For each anchor index ``t``, only scaled features in ``[t - L + 1, t]`` are
    placed into the window so zero future information leaks into any split.

    Args:
        X_train: Scaled Train features ``(N_tr, F)``.
        X_val: Scaled Validation features ``(N_va, F)``.
        X_test: Scaled Test features ``(N_te, F)``.
        y_train_scaled: Scaled Train target prices ``(N_tr,)``.
        y_val_scaled: Scaled Validation target prices ``(N_va,)``.
        y_test_scaled: Scaled Test target prices ``(N_te,)``.
        train_df: Raw Train DataFrame with ``trade_date``, ``price_col``, ``target_col``.
        val_df: Raw Validation DataFrame.
        test_df: Raw Test DataFrame.
        scaler_y: Target scaler fitted strictly on Train.
        base_feature_names: List of ``F`` feature names.
        window_size: Look-back window length ``L``.
        price_col: Anchor close column in VND (default ``'hpg_close'``).
        target_col: Next-session target close column in VND (default ``'target_next_close'``).

    Returns:
        :class:`SequenceWindowDataset` containing ``float32`` 3D tensors and VND targets.
    """
    X_all = np.vstack([X_train, X_val, X_test]).astype(np.float32, copy=False)
    y_scaled_all = np.concatenate([y_train_scaled, y_val_scaled, y_test_scaled]).astype(
        np.float32, copy=False
    )

    combined_df = pd.concat([train_df, val_df, test_df], axis=0, ignore_index=True)
    raw_targets = combined_df[target_col].to_numpy(dtype=np.float64)
    current_closes = combined_df[price_col].to_numpy(dtype=np.float64)
    anchor_scaled_all = (
        scaler_y.transform(current_closes.reshape(-1, 1)).ravel().astype(np.float32)
    )
    dates_all = (
        pd.to_datetime(combined_df["trade_date"]).dt.strftime("%Y-%m-%d").to_numpy(dtype=str)
    )

    train_end = len(X_train)
    val_end = train_end + len(X_val)
    n_total = len(X_all)
    n_features = X_all.shape[1]

    if not (2 <= window_size <= train_end < val_end < n_total):
        raise ValueError(
            f"Invalid window/split dimensions: L={window_size}, train_end={train_end}, "
            f"val_end={val_end}, total={n_total}."
        )

    def _collect(indices: list[int]) -> np.ndarray:
        tensor = np.empty((len(indices), window_size, n_features), dtype=np.float32)
        for pos, anchor in enumerate(indices):
            tensor[pos] = X_all[anchor - window_size + 1 : anchor + 1]
        return tensor

    train_idx = list(range(window_size - 1, train_end))
    val_idx = list(range(train_end, val_end))
    test_idx = list(range(val_end, n_total))

    X_tr_seq = _collect(train_idx)
    X_va_seq = _collect(val_idx)
    X_te_seq = _collect(test_idx)

    for arr_name, arr in (("X_train", X_tr_seq), ("X_val", X_va_seq), ("X_test", X_te_seq)):
        if not np.isfinite(arr).all():
            raise ValueError(f"Non-finite values detected in sequence tensor {arr_name}.")

    return SequenceWindowDataset(
        window_size=int(window_size),
        feature_names=list(base_feature_names),
        X_train=X_tr_seq,
        X_val=X_va_seq,
        X_test=X_te_seq,
        anchor_train_scaled=anchor_scaled_all[train_idx],
        anchor_val_scaled=anchor_scaled_all[val_idx],
        anchor_test_scaled=anchor_scaled_all[test_idx],
        y_train_scaled=y_scaled_all[train_idx],
        y_val_scaled=y_scaled_all[val_idx],
        y_test_scaled=y_scaled_all[test_idx],
        y_train_raw=raw_targets[train_idx],
        y_val_raw=raw_targets[val_idx],
        y_test_raw=raw_targets[test_idx],
        train_current_close=current_closes[train_idx],
        val_current_close=current_closes[val_idx],
        test_current_close=current_closes[test_idx],
        train_dates=dates_all[train_idx],
        val_dates=dates_all[val_idx],
        test_dates=dates_all[test_idx],
    )


class _PredictionHead(nn.Module):
    """LayerNorm + 2-layer MLP prediction head with optional anchor residual skip."""

    def __init__(self, in_dim: int, dropout: float = 0.2, use_anchor_skip: bool = True) -> None:
        super().__init__()
        hidden = max(16, in_dim // 2)
        self.use_anchor_skip = use_anchor_skip
        self.head = nn.Sequential(
            nn.LayerNorm(in_dim),
            nn.Linear(in_dim, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, 1),
        )

    def forward(
        self,
        features: torch.Tensor,
        anchor_close_scaled: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Map encoded sequence vector ``(B, in_dim)`` to scaled price ``(B, 1)``."""
        out = self.head(features)
        if self.use_anchor_skip and anchor_close_scaled is not None:
            return anchor_close_scaled.view(-1, 1) + out
        return out


class VanillaLSTMNet(nn.Module):
    """Multi-layer unidirectional LSTM baseline for 1-step-ahead price forecasting."""

    def __init__(
        self,
        input_dim: int,
        hidden_size: int = 64,
        num_layers: int = 2,
        dropout: float = 0.2,
        use_anchor_skip: bool = True,
    ) -> None:
        super().__init__()
        rnn_dropout = dropout if num_layers > 1 else 0.0
        self.lstm = nn.LSTM(
            input_size=input_dim,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=rnn_dropout,
            bidirectional=False,
        )
        self.proj = _PredictionHead(hidden_size, dropout=dropout, use_anchor_skip=use_anchor_skip)

    def forward(
        self,
        x_seq: torch.Tensor,
        anchor_close_scaled: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Forward pass: ``x_seq`` ``(B, L, F)`` -> ``(B, 1)``."""
        seq_out, _ = self.lstm(x_seq)
        last_hidden = seq_out[:, -1, :]
        return self.proj(last_hidden, anchor_close_scaled)


class BiLSTMNet(nn.Module):
    """Bidirectional LSTM baseline operating strictly inside each causal window."""

    def __init__(
        self,
        input_dim: int,
        hidden_size: int = 64,
        num_layers: int = 2,
        dropout: float = 0.2,
        use_anchor_skip: bool = True,
    ) -> None:
        super().__init__()
        rnn_dropout = dropout if num_layers > 1 else 0.0
        self.bilstm = nn.LSTM(
            input_size=input_dim,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=rnn_dropout,
            bidirectional=True,
        )
        self.proj = _PredictionHead(
            hidden_size * 2, dropout=dropout, use_anchor_skip=use_anchor_skip
        )

    def forward(
        self,
        x_seq: torch.Tensor,
        anchor_close_scaled: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Forward pass: ``x_seq`` ``(B, L, F)`` -> ``(B, 1)``."""
        seq_out, _ = self.bilstm(x_seq)
        last_hidden = seq_out[:, -1, :]
        return self.proj(last_hidden, anchor_close_scaled)


class GRUNet(nn.Module):
    """Multi-layer Gated Recurrent Unit (GRU) baseline."""

    def __init__(
        self,
        input_dim: int,
        hidden_size: int = 64,
        num_layers: int = 2,
        dropout: float = 0.2,
        use_anchor_skip: bool = True,
    ) -> None:
        super().__init__()
        rnn_dropout = dropout if num_layers > 1 else 0.0
        self.gru = nn.GRU(
            input_size=input_dim,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=rnn_dropout,
        )
        self.proj = _PredictionHead(hidden_size, dropout=dropout, use_anchor_skip=use_anchor_skip)

    def forward(
        self,
        x_seq: torch.Tensor,
        anchor_close_scaled: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Forward pass: ``x_seq`` ``(B, L, F)`` -> ``(B, 1)``."""
        seq_out, _ = self.gru(x_seq)
        last_hidden = seq_out[:, -1, :]
        return self.proj(last_hidden, anchor_close_scaled)


class _CausalConvBlock(nn.Module):
    """Left-padded causal 1D convolution block over temporal sequence axis."""

    def __init__(self, in_ch: int, out_ch: int, kernel_size: int, dropout: float) -> None:
        super().__init__()
        self.left_pad = max(0, kernel_size - 1)
        self.conv = nn.Conv1d(in_ch, out_ch, kernel_size=kernel_size, padding=0)
        self.norm = nn.BatchNorm1d(out_ch)
        self.act = nn.GELU()
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Apply causal 1D convolution on ``(B, C, L)`` preserving length ``L``."""
        if self.left_pad > 0:
            x = F.pad(x, (self.left_pad, 0))
        return self.drop(self.act(self.norm(self.conv(x))))


class CNN1DNet(nn.Module):
    """Stacked causal 1D-CNN baseline extracting local temporal patterns."""

    def __init__(
        self,
        input_dim: int,
        channels: list[int] | tuple[int, ...] = (64, 64),
        kernel_size: int = 3,
        dropout: float = 0.2,
        use_anchor_skip: bool = True,
    ) -> None:
        super().__init__()
        layers: list[nn.Module] = []
        in_ch = input_dim
        for out_ch in channels:
            layers.append(
                _CausalConvBlock(
                    in_ch=in_ch,
                    out_ch=int(out_ch),
                    kernel_size=int(kernel_size),
                    dropout=dropout,
                )
            )
            in_ch = int(out_ch)
        self.backbone = nn.Sequential(*layers)
        self.proj = _PredictionHead(in_ch * 2, dropout=dropout, use_anchor_skip=use_anchor_skip)

    def forward(
        self,
        x_seq: torch.Tensor,
        anchor_close_scaled: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Forward pass: ``x_seq`` ``(B, L, F)`` -> ``(B, 1)``."""
        x_ch = x_seq.transpose(1, 2)  # (B, F, L)
        feat_map = self.backbone(x_ch)  # (B, C, L)
        last_step = feat_map[:, :, -1]
        mean_pool = feat_map.mean(dim=-1)
        pooled = torch.cat([last_step, mean_pool], dim=-1)
        return self.proj(pooled, anchor_close_scaled)


def build_single_dl_model(
    arch_name: str,
    input_dim: int,
    dl_cfg: dict[str, Any],
) -> nn.Module:
    """Instantiate a Single Deep Learning baseline from YAML configuration.

    Args:
        arch_name: One of ``'LSTM'``, ``'BiLSTM'``, ``'GRU'``, or ``'1D-CNN'``.
        input_dim: Number of input features ``F`` per trading session.
        dl_cfg: ``baselines.dl_params`` mapping from ``configs/models_config.yaml``.

    Returns:
        Initialized PyTorch ``nn.Module``.
    """
    key = arch_name.strip().lower()
    hidden_size = int(dl_cfg.get("hidden_size", 64))
    num_layers = int(dl_cfg.get("num_layers", 2))
    dropout = float(dl_cfg.get("dropout", 0.2))
    use_anchor_skip = bool(dl_cfg.get("use_anchor_skip", True))

    if key in {"lstm", "vanilla_lstm"}:
        return VanillaLSTMNet(
            input_dim=input_dim,
            hidden_size=hidden_size,
            num_layers=num_layers,
            dropout=dropout,
            use_anchor_skip=use_anchor_skip,
        )
    if key in {"bilstm", "bi-lstm"}:
        return BiLSTMNet(
            input_dim=input_dim,
            hidden_size=hidden_size,
            num_layers=num_layers,
            dropout=dropout,
            use_anchor_skip=use_anchor_skip,
        )
    if key == "gru":
        return GRUNet(
            input_dim=input_dim,
            hidden_size=hidden_size,
            num_layers=num_layers,
            dropout=dropout,
            use_anchor_skip=use_anchor_skip,
        )
    if key in {"1d-cnn", "1d_cnn", "cnn1d"}:
        channels = [int(c) for c in dl_cfg.get("cnn_channels", [64, 64])]
        kernel_size = int(dl_cfg.get("cnn_kernel_size", 3))
        return CNN1DNet(
            input_dim=input_dim,
            channels=channels,
            kernel_size=kernel_size,
            dropout=dropout,
            use_anchor_skip=use_anchor_skip,
        )
    raise ValueError(f"Unsupported DL baseline architecture '{arch_name}'.")


def _build_loss_fn(dl_cfg: dict[str, Any]) -> nn.Module:
    """Create regression loss function from configuration."""
    loss_type = str(dl_cfg.get("loss_type", "huber")).strip().lower()
    if loss_type == "mse":
        return nn.MSELoss()
    delta = float(dl_cfg.get("huber_delta", 0.02))
    return nn.HuberLoss(delta=delta)


@torch.no_grad()
def _predict_scaled(
    model: nn.Module,
    X_seq: np.ndarray,
    anchor_scaled: np.ndarray,
    batch_size: int,
    device: torch.device,
) -> np.ndarray:
    """Run batched inference in eval mode and return 1D scaled predictions."""
    model.eval()
    preds: list[np.ndarray] = []
    n_samples = len(X_seq)
    for start in range(0, n_samples, batch_size):
        xb = torch.from_numpy(X_seq[start : start + batch_size]).to(device)
        ab = torch.from_numpy(anchor_scaled[start : start + batch_size]).to(device)
        out = model(xb, ab).squeeze(-1).cpu().numpy()
        preds.append(out)
    return np.concatenate(preds, axis=0).astype(np.float64)


def train_single_dl_model(
    arch_name: str,
    seq_ds: SequenceWindowDataset,
    scaler_y: MinMaxScaler | StandardScaler,
    dl_cfg: dict[str, Any],
    direction_threshold: float = 0.005,
    seed: int = 42,
    device: torch.device | None = None,
) -> DLTrainingOutput:
    """Train one Single DL baseline on Train, early-stop on Val RMSE, and evaluate on Test.

    Args:
        arch_name: Architecture name (``'LSTM'``, ``'BiLSTM'``, ``'GRU'``, ``'1D-CNN'``).
        seq_ds: :class:`SequenceWindowDataset` for look-back length ``L``.
        scaler_y: Train-fitted target scaler for VND reconstruction.
        dl_cfg: Hyperparameter mapping from ``configs/models_config.yaml``.
        direction_threshold: Threshold for directional metrics (default ``0.005``).
        seed: Global deterministic seed (default ``42``).
        device: Target PyTorch device (auto-detects CUDA/CPU if ``None``).

    Returns:
        :class:`DLTrainingOutput` with best checkpoint, learning history, and VND predictions.
    """
    set_global_seed(seed)
    dev = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")

    batch_size = int(dl_cfg.get("batch_size", 32))
    max_epochs = int(dl_cfg.get("max_epochs", 60))
    patience = int(dl_cfg.get("early_stopping_patience", 10))
    lr = float(dl_cfg.get("learning_rate", 0.001))
    weight_decay = float(dl_cfg.get("weight_decay", 0.0001))
    grad_clip = float(dl_cfg.get("grad_clip_norm", 1.0))

    model = build_single_dl_model(
        arch_name=arch_name,
        input_dim=seq_ds.X_train.shape[2],
        dl_cfg=dl_cfg,
    ).to(dev)
    criterion = _build_loss_fn(dl_cfg)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=max(2, patience // 3)
    )

    train_tensor_ds = TensorDataset(
        torch.from_numpy(seq_ds.X_train),
        torch.from_numpy(seq_ds.anchor_train_scaled),
        torch.from_numpy(seq_ds.y_train_scaled),
    )
    dl_gen = torch.Generator()
    dl_gen.manual_seed(seed)
    train_loader = DataLoader(
        train_tensor_ds,
        batch_size=batch_size,
        shuffle=True,
        generator=dl_gen,
    )

    best_val_rmse = float("inf")
    best_epoch = 1
    best_state = copy.deepcopy(model.state_dict())
    epochs_no_improve = 0
    history_rows: list[dict[str, Any]] = []

    t0 = time.perf_counter()
    for epoch in range(1, max_epochs + 1):
        model.train()
        train_loss_sum = 0.0
        n_seen = 0
        for xb, ab, yb in train_loader:
            xb = xb.to(dev)
            ab = ab.to(dev)
            yb = yb.to(dev).view(-1, 1)

            optimizer.zero_grad(set_to_none=True)
            pred = model(xb, ab)
            loss = criterion(pred, yb)
            loss.backward()
            if grad_clip > 0.0:
                nn.utils.clip_grad_norm_(model.parameters(), max_norm=grad_clip)
            optimizer.step()

            bs = len(xb)
            train_loss_sum += float(loss.item()) * bs
            n_seen += bs

        train_loss = train_loss_sum / max(1, n_seen)

        # Evaluate Validation strictly in eval mode
        val_pred_scaled = _predict_scaled(
            model, seq_ds.X_val, seq_ds.anchor_val_scaled, batch_size=batch_size, device=dev
        )
        with torch.no_grad():
            val_loss = float(
                criterion(
                    torch.from_numpy(val_pred_scaled.astype(np.float32)).view(-1, 1),
                    torch.from_numpy(seq_ds.y_val_scaled).view(-1, 1),
                ).item()
            )
        val_pred_vnd = inverse_transform_target(scaler_y, val_pred_scaled)
        val_rmse = float(np.sqrt(np.mean((seq_ds.y_val_raw - val_pred_vnd) ** 2)))

        scheduler.step(val_rmse)
        current_lr = float(optimizer.param_groups[0]["lr"])
        history_rows.append(
            {
                "model": arch_name,
                "window_size": seq_ds.window_size,
                "epoch": epoch,
                "train_loss": train_loss,
                "val_loss": val_loss,
                "val_rmse_vnd": val_rmse,
                "lr": current_lr,
            }
        )

        if val_rmse < best_val_rmse - 1e-6:
            best_val_rmse = val_rmse
            best_epoch = epoch
            best_state = copy.deepcopy(model.state_dict())
            epochs_no_improve = 0
        else:
            epochs_no_improve += 1
            if epochs_no_improve >= patience:
                break

    elapsed_sec = time.perf_counter() - t0
    model.load_state_dict(best_state)

    val_pred_scaled_best = _predict_scaled(
        model, seq_ds.X_val, seq_ds.anchor_val_scaled, batch_size=batch_size, device=dev
    )
    test_pred_scaled_best = _predict_scaled(
        model, seq_ds.X_test, seq_ds.anchor_test_scaled, batch_size=batch_size, device=dev
    )

    val_pred_vnd = inverse_transform_target(scaler_y, val_pred_scaled_best)
    test_pred_vnd = inverse_transform_target(scaler_y, test_pred_scaled_best)

    val_metrics = evaluate_hpg_forecast(
        seq_ds.val_current_close, seq_ds.y_val_raw, val_pred_vnd, threshold=direction_threshold
    )
    test_metrics = evaluate_hpg_forecast(
        seq_ds.test_current_close, seq_ds.y_test_raw, test_pred_vnd, threshold=direction_threshold
    )

    return DLTrainingOutput(
        arch_name=arch_name,
        window_size=seq_ds.window_size,
        model=model.cpu(),
        best_epoch=best_epoch,
        best_val_rmse=best_val_rmse,
        elapsed_sec=float(elapsed_sec),
        history_df=pd.DataFrame(history_rows),
        val_pred_vnd=val_pred_vnd,
        test_pred_vnd=test_pred_vnd,
        val_metrics=val_metrics,
        test_metrics=test_metrics,
    )


def run_dl_single_baselines(
    split_artifacts: dict[str, Any],
    models_cfg: dict[str, Any],
    seed: int = 42,
) -> DLBaselineResult:
    """Train and evaluate LSTM, BiLSTM, GRU, and 1D-CNN across configured look-backs.

    Selects optimal look-back window ``L*`` per architecture strictly based on
    ``Validation RMSE`` (zero Test leakage), then reports Test metrics in VND.

    Args:
        split_artifacts: Output of :func:`src.features.splitter.load_split_artifacts`.
        models_cfg: Parsed dictionary from ``configs/models_config.yaml``.
        seed: Global deterministic seed (default ``42``).

    Returns:
        :class:`DLBaselineResult` with validation grid, test metrics, history, and models.
    """
    baselines_cfg = models_cfg.get("baselines", {})
    eval_cfg = baselines_cfg.get("evaluation", {})
    dl_cfg = baselines_cfg.get("dl_params", {})
    threshold = float(eval_cfg.get("direction_threshold", 0.005))

    architectures = list(dl_cfg.get("architectures", ["LSTM", "BiLSTM", "GRU", "1D-CNN"]))
    tune_lb = bool(dl_cfg.get("tune_lookback_on_val", True))
    default_lb = int(dl_cfg.get("default_lookback", 20))
    lookback_windows = (
        [int(w) for w in dl_cfg.get("lookback_windows", [10, 20, 60])]
        if tune_lb
        else [default_lb]
    )

    metadata = split_artifacts["metadata"]
    base_feature_names = list(metadata["feature_names"])
    price_col = str(metadata.get("price_col", "hpg_close"))
    target_col = str(metadata.get("target_col", "target_next_close"))
    scaler_y = split_artifacts["scaler_y"]

    train_raw = split_artifacts["train_raw"]
    val_raw = split_artifacts["val_raw"]
    test_raw = split_artifacts["test_raw"]
    train_scaled = split_artifacts["train_scaled"]
    val_scaled = split_artifacts["val_scaled"]
    test_scaled = split_artifacts["test_scaled"]

    X_train = train_scaled[base_feature_names].to_numpy(dtype=np.float32)
    X_val = val_scaled[base_feature_names].to_numpy(dtype=np.float32)
    X_test = test_scaled[base_feature_names].to_numpy(dtype=np.float32)

    y_train_scaled = train_scaled["target_next_close_scaled"].to_numpy(dtype=np.float32)
    y_val_scaled = val_scaled["target_next_close_scaled"].to_numpy(dtype=np.float32)
    y_test_scaled = test_scaled["target_next_close_scaled"].to_numpy(dtype=np.float32)

    grid_rows: list[dict[str, Any]] = []
    runs_by_arch: dict[str, list[DLTrainingOutput]] = {}

    for win_len in lookback_windows:
        seq_ds = build_sequence_sliding_windows(
            X_train=X_train,
            X_val=X_val,
            X_test=X_test,
            y_train_scaled=y_train_scaled,
            y_val_scaled=y_val_scaled,
            y_test_scaled=y_test_scaled,
            train_df=train_raw,
            val_df=val_raw,
            test_df=test_raw,
            scaler_y=scaler_y,
            base_feature_names=base_feature_names,
            window_size=win_len,
            price_col=price_col,
            target_col=target_col,
        )

        for arch in architectures:
            out = train_single_dl_model(
                arch_name=arch,
                seq_ds=seq_ds,
                scaler_y=scaler_y,
                dl_cfg=dl_cfg,
                direction_threshold=threshold,
                seed=seed,
            )
            runs_by_arch.setdefault(arch, []).append(out)
            grid_rows.append(
                {
                    "model": arch,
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
                "%-7s | L=%2d | BestEpoch=%2d | Val_RMSE=%7.2f VND | Test_RMSE=%7.2f VND | %.2fs",
                arch,
                win_len,
                out.best_epoch,
                out.val_metrics["rmse"],
                out.test_metrics["rmse"],
                out.elapsed_sec,
            )

    lookback_grid_df = (
        pd.DataFrame(grid_rows)
        .sort_values(["model", "val_rmse"], ascending=[True, True])
        .reset_index(drop=True)
    )

    val_rows: list[dict[str, Any]] = []
    test_rows: list[dict[str, Any]] = []
    history_frames: list[pd.DataFrame] = []
    val_preds: dict[str, np.ndarray] = {}
    test_preds: dict[str, np.ndarray] = {}
    best_lookbacks: dict[str, int] = {}
    best_models: dict[str, nn.Module] = {}
    best_epochs: dict[str, int] = {}

    for arch, arch_runs in runs_by_arch.items():
        best_run = min(arch_runs, key=lambda r: r.val_metrics["rmse"])
        best_L = best_run.window_size
        best_lookbacks[arch] = best_L
        best_models[arch] = best_run.model
        best_epochs[arch] = best_run.best_epoch
        val_preds[arch] = best_run.val_pred_vnd
        test_preds[arch] = best_run.test_pred_vnd
        history_frames.append(best_run.history_df)

        order_desc = f"L={best_L}, epoch={best_run.best_epoch}"
        val_rows.append(
            {
                "model": arch,
                "family": "Single DL",
                "order": order_desc,
                "elapsed_sec": best_run.elapsed_sec,
                **best_run.val_metrics,
            }
        )
        test_rows.append(
            {
                "model": arch,
                "family": "Single DL",
                "order": order_desc,
                "elapsed_sec": best_run.elapsed_sec,
                **best_run.test_metrics,
            }
        )

        logger.info(
            "Selected best look-back for %-7s: L*=%2d (epoch=%2d) | Val_RMSE=%.2f | Test_RMSE=%.2f",
            arch,
            best_L,
            best_run.best_epoch,
            best_run.val_metrics["rmse"],
            best_run.test_metrics["rmse"],
        )

    training_history_df = (
        pd.concat(history_frames, axis=0, ignore_index=True) if history_frames else pd.DataFrame()
    )

    return DLBaselineResult(
        lookback_grid_df=lookback_grid_df,
        val_metrics_df=pd.DataFrame(val_rows),
        test_metrics_df=pd.DataFrame(test_rows),
        training_history_df=training_history_df,
        val_predictions=val_preds,
        test_predictions=test_preds,
        best_lookbacks=best_lookbacks,
        best_models=best_models,
        best_epochs=best_epochs,
    )
