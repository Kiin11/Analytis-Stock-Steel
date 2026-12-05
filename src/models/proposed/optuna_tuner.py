"""Optuna Bayesian hyperparameter optimization (T3.5) and Val residual fitting (EXP-12)."""

from __future__ import annotations

import copy
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import optuna
import pandas as pd
import seaborn as sns
import torch
import yaml
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.model_selection import TimeSeriesSplit
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from src.evaluation.metrics import evaluate_hpg_forecast
from src.features.splitter import inverse_transform_target
from src.models.proposed.dual_branch_net import (
    DualBranchDataset,
    DualBranchHybridNet,
    ProposedTrainingOutput,
    _predict_dual_branch,
    build_dual_branch_dataset,
)
from src.utils.config import resolve_project_path
from src.utils.logger import get_logger
from src.utils.seed import set_global_seed

logger = get_logger(__name__)

RESIDUAL_STATIONARY_COLS: tuple[str, ...] = (
    "hpg_log_return",
    "rsi_14",
    "macd_hist",
    "stoch_k_14",
    "atr_14",
    "hsg_log_return",
    "nkg_log_return",
    "vnindex_log_return",
    "iron_ore_log_return",
    "hrc_steel_log_return",
)


@dataclass
class OptunaStudyResult:
    """Summary of completed Optuna hyperparameter optimization study."""

    best_params: dict[str, Any]
    best_val_rmse: float
    n_trials: int
    n_pruned: int
    n_completed: int
    best_config_path: Path
    trials_csv_path: Path
    sqlite_path: Path
    plot_path: Path
    trials_df: pd.DataFrame


@dataclass
class ResidualBoosterOutput:
    """Out-of-sample / Validation residual fitting output (EXP-12, Core Rule 5)."""

    variant_name: str
    backend: str
    best_shrinkage_beta: float
    elapsed_sec: float
    val_pred_vnd: np.ndarray
    test_pred_vnd: np.ndarray
    val_metrics: dict[str, float]
    test_metrics: dict[str, float]


def _train_optuna_trial(
    trial: optuna.Trial,
    dual_ds: DualBranchDataset,
    scaler_y: Any,
    base_cfg: dict[str, Any],
    trial_params: dict[str, Any],
    max_epochs: int = 22,
    patience: int = 5,
    seed: int = 42,
) -> float:
    """Train a single Optuna trial with epoch-level MedianPruner reporting on Val_RMSE."""
    set_global_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    batch_size = int(trial_params["batch_size"])
    lr = float(trial_params["learning_rate"])
    dropout = float(trial_params["dropout"])
    spatial_filters = int(trial_params["spatial_cnn_filters"])
    temporal_hidden = int(trial_params["temporal_lstm_hidden"])
    weight_decay = float(base_cfg.get("weight_decay", 0.0001))
    grad_clip = float(base_cfg.get("grad_clip_norm", 1.0))
    dir_weight = float(base_cfg.get("direction_loss_weight", 0.05))
    huber_delta = float(base_cfg.get("huber_delta", 0.02))

    criterion = nn.HuberLoss(delta=huber_delta)
    model = DualBranchHybridNet(
        spatial_dim=dual_ds.X_spatial_train.shape[2],
        temporal_dim=dual_ds.X_temporal_train.shape[2],
        spatial_filters=spatial_filters,
        spatial_kernel_size=int(base_cfg.get("spatial_kernel_size", 3)),
        spatial_dilation_rates=list(base_cfg.get("spatial_dilation_rates", [1, 2])),
        temporal_hidden=temporal_hidden,
        temporal_layers=int(base_cfg.get("temporal_lstm_layers", 2)),
        attention_dim=int(base_cfg.get("attention_dim", 64)),
        pred_hidden_dim=int(base_cfg.get("prediction_hidden_dim", 64)),
        dropout=dropout,
        use_spatial=True,
        use_attention=True,
        use_anchor_skip=bool(base_cfg.get("use_anchor_skip", True)),
    ).to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=max(2, patience // 2)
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
    no_improve = 0

    for epoch in range(1, max_epochs + 1):
        model.train()
        for xs, xt, ab, yb in train_loader:
            xs = xs.to(device)
            xt = xt.to(device)
            ab = ab.to(device)
            yb = yb.to(device).view(-1, 1)

            optimizer.zero_grad(set_to_none=True)
            pred = model(xs, xt, ab, return_weights=False)
            reg_loss = criterion(pred, yb)
            if dir_weight > 0.0:
                anchor_col = ab.view(-1, 1)
                loss = reg_loss + dir_weight * torch.mean(
                    torch.relu(-(pred - anchor_col) * (yb - anchor_col))
                )
            else:
                loss = reg_loss
            loss.backward()
            if grad_clip > 0.0:
                nn.utils.clip_grad_norm_(model.parameters(), max_norm=grad_clip)
            optimizer.step()

        val_pred_s, _, _ = _predict_dual_branch(
            model,
            dual_ds.X_spatial_val,
            dual_ds.X_temporal_val,
            dual_ds.anchor_val_scaled,
            batch_size=batch_size,
            device=device,
        )
        val_pred_vnd = inverse_transform_target(scaler_y, val_pred_s)
        val_rmse = float(np.sqrt(np.mean((dual_ds.y_val_raw - val_pred_vnd) ** 2)))
        scheduler.step(val_rmse)

        if val_rmse < best_val_rmse - 1e-6:
            best_val_rmse = val_rmse
            no_improve = 0
        else:
            no_improve += 1

        trial.report(val_rmse, step=epoch)
        if trial.should_prune():
            raise optuna.TrialPruned()
        if no_improve >= patience:
            break

    return best_val_rmse


def _plot_optuna_history(
    trials_df: pd.DataFrame,
    save_path: Path,
    dpi: int = 300,
) -> Path:
    """Plot Optuna optimization history and look-back comparison across trials."""
    sns.set_theme(style="whitegrid", context="paper")
    completed = trials_df[trials_df["state"] == "COMPLETE"].sort_values("number").copy()

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    if not completed.empty:
        axes[0].scatter(
            completed["number"],
            completed["value"],
            color="#1f77b4",
            alpha=0.75,
            label="Completed Trial Val_RMSE",
        )
        best_so_far = completed["value"].cummin()
        axes[0].plot(
            completed["number"],
            best_so_far,
            color="#d62728",
            linewidth=2.2,
            label="Best-So-Far Val_RMSE",
        )
        axes[0].set_title("Optuna TPE Optimization History (Validation RMSE)", fontweight="bold")
        axes[0].set_xlabel("Trial Number")
        axes[0].set_ylabel("Validation RMSE (VND)")
        axes[0].legend(frameon=True)

        if "params_window_size" in completed.columns:
            sns.boxplot(
                data=completed,
                x="params_window_size",
                y="value",
                ax=axes[1],
                color="#2ca02c",
            )
            sns.stripplot(
                data=completed,
                x="params_window_size",
                y="value",
                ax=axes[1],
                color="#111111",
                alpha=0.65,
                size=5,
            )
            axes[1].set_title("Validation RMSE Distribution by Look-Back L", fontweight="bold")
            axes[1].set_xlabel("Look-Back Window Size L")
            axes[1].set_ylabel("Validation RMSE (VND)")

    fig.suptitle(
        "Task T3.5: Optuna Bayesian Hyperparameter Optimization (HPG Validation Set)",
        fontsize=13,
        fontweight="bold",
    )
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(save_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    return save_path


def run_optuna_study(
    split_artifacts: dict[str, Any],
    models_cfg: dict[str, Any],
    models_config_path: str | Path = "models_config.yaml",
    features_config_path: str | Path = "features_config.yaml",
    n_trials: int = 30,
    tuning_max_epochs: int = 22,
    tuning_patience: int = 5,
    seed: int = 42,
) -> OptunaStudyResult:
    """Run Task T3.5 Bayesian Optuna hyperparameter optimization strictly on Validation."""
    set_global_seed(seed)
    proposed_cfg = copy.deepcopy(models_cfg["proposed_dual_branch"])
    out_dir = resolve_project_path(proposed_cfg.get("output_dir", "experiments/proposed"))
    out_dir.mkdir(parents=True, exist_ok=True)
    dpi = int(proposed_cfg.get("figure_dpi", 300))

    sqlite_path = out_dir / "optuna_study.db"
    if sqlite_path.exists():
        sqlite_path.unlink()
    storage_url = f"sqlite:///{sqlite_path.as_posix()}"

    lookbacks = [int(w) for w in proposed_cfg.get("lookback_windows", [10, 20, 60])]
    include_velocity = bool(proposed_cfg.get("include_decomp_velocity", True))
    decomp_method = str(proposed_cfg.get("default_decomp_method", "vmd")).lower()
    scaler_y = split_artifacts["scaler_y"]

    # Preload datasets in memory once so trials stay fast
    ds_cache: dict[int, DualBranchDataset] = {
        win_len: build_dual_branch_dataset(
            split_artifacts=split_artifacts,
            window_size=win_len,
            decomp_method=decomp_method,
            use_decomp=True,
            include_velocity=include_velocity,
            models_config_path=models_config_path,
            features_config_path=features_config_path,
        )
        for win_len in lookbacks
    }

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    sampler = optuna.samplers.TPESampler(seed=seed)
    pruner = optuna.pruners.MedianPruner(n_startup_trials=6, n_warmup_steps=5)
    study = optuna.create_study(
        study_name="hpg_dual_branch_vmd_t35",
        storage=storage_url,
        direction="minimize",
        sampler=sampler,
        pruner=pruner,
    )

    # Seed Trial 0 with the known strong default configuration
    study.enqueue_trial(
        {
            "window_size": int(proposed_cfg.get("default_lookback", 20)),
            "learning_rate": float(proposed_cfg.get("learning_rate", 0.0015)),
            "spatial_cnn_filters": int(proposed_cfg.get("spatial_cnn_filters", 64)),
            "temporal_lstm_hidden": int(proposed_cfg.get("temporal_lstm_hidden", 64)),
            "dropout": float(proposed_cfg.get("dropout", 0.2)),
            "batch_size": int(proposed_cfg.get("batch_size", 64)),
        }
    )

    def _objective(trial: optuna.Trial) -> float:
        win_len = int(trial.suggest_categorical("window_size", lookbacks))
        trial_params = {
            "window_size": win_len,
            "learning_rate": trial.suggest_float("learning_rate", 1e-4, 5e-3, log=True),
            "spatial_cnn_filters": int(trial.suggest_categorical("spatial_cnn_filters", [32, 64, 96])),
            "temporal_lstm_hidden": int(trial.suggest_categorical("temporal_lstm_hidden", [32, 64, 96])),
            "dropout": float(trial.suggest_float("dropout", 0.10, 0.35)),
            "batch_size": int(trial.suggest_categorical("batch_size", [32, 64, 128])),
        }
        return _train_optuna_trial(
            trial=trial,
            dual_ds=ds_cache[win_len],
            scaler_y=scaler_y,
            base_cfg=proposed_cfg,
            trial_params=trial_params,
            max_epochs=tuning_max_epochs,
            patience=tuning_patience,
            seed=seed,
        )

    logger.info("Running Task T3.5 Optuna study (%d trials, SQLite=%s)...", n_trials, sqlite_path)
    t0 = time.perf_counter()
    study.optimize(_objective, n_trials=int(n_trials), show_progress_bar=False)
    elapsed = time.perf_counter() - t0

    trials_df = study.trials_dataframe()
    trials_csv_path = out_dir / "optuna_trials.csv"
    trials_df.to_csv(trials_csv_path, index=False)

    best_params = dict(study.best_trial.params)
    best_val_rmse = float(study.best_trial.value)

    best_cfg = copy.deepcopy(proposed_cfg)
    best_cfg["default_decomp_method"] = decomp_method
    best_cfg["default_lookback"] = int(best_params["window_size"])
    best_cfg["learning_rate"] = float(round(float(best_params["learning_rate"]), 6))
    best_cfg["spatial_cnn_filters"] = int(best_params["spatial_cnn_filters"])
    best_cfg["temporal_lstm_hidden"] = int(best_params["temporal_lstm_hidden"])
    best_cfg["dropout"] = float(round(float(best_params["dropout"]), 4))
    best_cfg["batch_size"] = int(best_params["batch_size"])

    best_config_path = resolve_project_path("configs/best_hyperparams.yaml")
    best_payload = {
        "optuna_study_name": study.study_name,
        "n_trials": int(n_trials),
        "best_trial_number": int(study.best_trial.number),
        "best_val_rmse_vnd": round(best_val_rmse, 4),
        "elapsed_sec": round(elapsed, 2),
        "best_params": best_params,
        "proposed_dual_branch": best_cfg,
    }
    best_config_path.write_text(
        yaml.safe_dump(best_payload, sort_keys=False, allow_unicode=True),
        encoding="utf-8",
    )

    plot_path = _plot_optuna_history(
        trials_df=trials_df,
        save_path=out_dir / "optuna_optimization_history.png",
        dpi=dpi,
    )

    n_pruned = int((trials_df["state"] == "PRUNED").sum())
    n_completed = int((trials_df["state"] == "COMPLETE").sum())
    logger.info(
        "Optuna T3.5 complete in %.1fs | Completed=%d, Pruned=%d | Best Trial #%d Val_RMSE=%.2f | %s",
        elapsed,
        n_completed,
        n_pruned,
        study.best_trial.number,
        best_val_rmse,
        best_params,
    )

    return OptunaStudyResult(
        best_params=best_params,
        best_val_rmse=best_val_rmse,
        n_trials=int(n_trials),
        n_pruned=n_pruned,
        n_completed=n_completed,
        best_config_path=best_config_path,
        trials_csv_path=trials_csv_path,
        sqlite_path=sqlite_path,
        plot_path=plot_path,
        trials_df=trials_df,
    )


def _build_residual_features(
    split_scaled_df: pd.DataFrame,
    pred_vnd: np.ndarray,
    current_close_vnd: np.ndarray,
    scaler_y: Any,
) -> np.ndarray:
    """Build stationary technical/macro features + DL predicted return delta."""
    cols = [c for c in RESIDUAL_STATIONARY_COLS if c in split_scaled_df.columns]
    base = split_scaled_df[cols].to_numpy(dtype=np.float64)
    pred_s = scaler_y.transform(pred_vnd.reshape(-1, 1)).ravel()
    curr_s = scaler_y.transform(current_close_vnd.reshape(-1, 1)).ravel()
    dl_delta = (pred_s - curr_s).reshape(-1, 1)
    return np.hstack([base, dl_delta])


def _instantiate_residual_estimator(seed: int = 42) -> tuple[Any, str]:
    """Instantiate a strongly regularized XGBRegressor (or GradientBoosting fallback)."""
    try:
        from xgboost import XGBRegressor

        est = XGBRegressor(
            n_estimators=80,
            learning_rate=0.03,
            max_depth=2,
            subsample=0.8,
            colsample_bytree=0.8,
            reg_alpha=0.5,
            reg_lambda=5.0,
            min_child_weight=10,
            random_state=seed,
            n_jobs=1,
        )
        return est, "xgboost.XGBRegressor"
    except ImportError:  # pragma: no cover
        est = GradientBoostingRegressor(
            n_estimators=80,
            learning_rate=0.03,
            max_depth=2,
            subsample=0.8,
            min_samples_leaf=10,
            random_state=seed,
        )
        return est, "sklearn.ensemble.GradientBoostingRegressor"


def fit_validation_residual_booster(
    split_artifacts: dict[str, Any],
    base_output: ProposedTrainingOutput,
    direction_threshold: float = 0.005,
    seed: int = 42,
) -> ResidualBoosterOutput:
    """Fit residual XGBoost strictly on out-of-training Validation residuals (Core Rule 5).

    Never trains on residuals generated from the DL model's own ``Train`` split.
    Uses chronological 3-fold ``TimeSeriesSplit`` on ``Validation`` to select optimal
    shrinkage ``beta in {0.0, 0.1, 0.2, 0.3, 0.5}`` before predicting on ``Test``.
    """
    t0 = time.perf_counter()
    scaler_y = split_artifacts["scaler_y"]
    val_scaled_df = split_artifacts["val_scaled"]
    test_scaled_df = split_artifacts["test_scaled"]
    val_raw_df = split_artifacts["val_raw"]
    test_raw_df = split_artifacts["test_raw"]

    price_col = str(split_artifacts["metadata"].get("price_col", "hpg_close"))
    target_col = str(split_artifacts["metadata"].get("target_col", "target_next_close"))

    val_curr = val_raw_df[price_col].to_numpy(dtype=np.float64)
    val_true_vnd = val_raw_df[target_col].to_numpy(dtype=np.float64)
    test_curr = test_raw_df[price_col].to_numpy(dtype=np.float64)
    test_true_vnd = test_raw_df[target_col].to_numpy(dtype=np.float64)

    X_res_val = _build_residual_features(val_scaled_df, base_output.val_pred_vnd, val_curr, scaler_y)
    X_res_test = _build_residual_features(
        test_scaled_df, base_output.test_pred_vnd, test_curr, scaler_y
    )

    val_pred_s = scaler_y.transform(base_output.val_pred_vnd.reshape(-1, 1)).ravel()
    val_true_s = scaler_y.transform(val_true_vnd.reshape(-1, 1)).ravel()
    test_pred_s = scaler_y.transform(base_output.test_pred_vnd.reshape(-1, 1)).ravel()
    r_val_s = val_true_s - val_pred_s

    # Chronological TimeSeriesSplit CV inside Validation to select residual shrinkage beta
    tscv = TimeSeriesSplit(n_splits=3)
    oof_mask = np.zeros(len(r_val_s), dtype=bool)
    oof_r_pred = np.zeros(len(r_val_s), dtype=np.float64)
    _, backend = _instantiate_residual_estimator(seed=seed)

    for tr_idx, va_idx in tscv.split(X_res_val):
        fold_est, _ = _instantiate_residual_estimator(seed=seed)
        fold_est.fit(X_res_val[tr_idx], r_val_s[tr_idx])
        oof_r_pred[va_idx] = fold_est.predict(X_res_val[va_idx])
        oof_mask[va_idx] = True

    best_beta = 0.0
    best_oof_rmse = float("inf")
    for beta in (0.0, 0.1, 0.2, 0.3, 0.5):
        cand_s = val_pred_s[oof_mask] + beta * oof_r_pred[oof_mask]
        cand_vnd = inverse_transform_target(scaler_y, cand_s)
        rmse = float(np.sqrt(np.mean((val_true_vnd[oof_mask] - cand_vnd) ** 2)))
        if rmse < best_oof_rmse:
            best_oof_rmse = rmse
            best_beta = beta

    final_est, backend = _instantiate_residual_estimator(seed=seed)
    final_est.fit(X_res_val, r_val_s)

    val_resid_pred_s = val_pred_s + best_beta * oof_r_pred
    test_resid_pred_s = test_pred_s + best_beta * final_est.predict(X_res_test)

    val_pred_vnd = inverse_transform_target(scaler_y, val_resid_pred_s)
    test_pred_vnd = inverse_transform_target(scaler_y, test_resid_pred_s)

    val_metrics = evaluate_hpg_forecast(
        val_curr, val_true_vnd, val_pred_vnd, threshold=direction_threshold
    )
    test_metrics = evaluate_hpg_forecast(
        test_curr, test_true_vnd, test_pred_vnd, threshold=direction_threshold
    )
    elapsed = time.perf_counter() - t0

    logger.info(
        "EXP-12 Residual Booster (%s) | beta=%.1f | Val_RMSE=%.2f -> Test_RMSE=%.2f | DA_bin=%.3f",
        backend,
        best_beta,
        val_metrics["rmse"],
        test_metrics["rmse"],
        test_metrics["da_binary"],
    )

    return ResidualBoosterOutput(
        variant_name="Proposed_VMD_Residual",
        backend=backend,
        best_shrinkage_beta=best_beta,
        elapsed_sec=float(elapsed),
        val_pred_vnd=val_pred_vnd,
        test_pred_vnd=test_pred_vnd,
        val_metrics=val_metrics,
        test_metrics=test_metrics,
    )
