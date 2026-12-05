"""Classical ML baselines (SVR, Random Forest, XGBoost) on causal sliding windows."""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.inspection import permutation_importance
from sklearn.svm import SVR

from src.evaluation.metrics import evaluate_hpg_forecast
from src.features.splitter import inverse_transform_target
from src.utils.logger import get_logger

logger = get_logger(__name__)

DEFAULT_SUMMARY_DRIVERS: tuple[str, ...] = (
    "hpg_close",
    "hpg_log_return",
    "hpg_volume",
    "rsi_14",
    "macd_hist",
    "atr_14",
    "iron_ore_price",
    "coking_coal_price",
    "hrc_steel_price",
    "vnindex_close",
    "usdvnd_rate",
    "dxy_index_lag1",
)


@dataclass
class TabularWindowDataset:
    """2D causal sliding-window dataset aligned across Train, Val, and Test splits."""

    window_size: int
    feature_names: list[str]
    X_train: np.ndarray
    X_val: np.ndarray
    X_test: np.ndarray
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
class MLBaselineResult:
    """Container for classical ML baseline results across lookback windows."""

    lookback_grid_df: pd.DataFrame
    val_metrics_df: pd.DataFrame
    test_metrics_df: pd.DataFrame
    val_predictions: dict[str, np.ndarray]
    test_predictions: dict[str, np.ndarray]
    best_lookbacks: dict[str, int]
    best_models: dict[str, Any]
    model_backends: dict[str, str]
    feature_importance_df: pd.DataFrame


def _resolve_driver_indices(
    base_feature_names: list[str],
    drivers: tuple[str, ...] = DEFAULT_SUMMARY_DRIVERS,
) -> list[tuple[int, str]]:
    """Return (column_index, column_name) pairs for key temporal driver features."""
    name_to_idx = {name: idx for idx, name in enumerate(base_feature_names)}
    resolved = [(name_to_idx[col], col) for col in drivers if col in name_to_idx]
    if not resolved:
        resolved = [(idx, col) for idx, col in enumerate(base_feature_names[: min(8, len(base_feature_names))])]
    return resolved


def _featurize_window(
    window: np.ndarray,
    base_feature_names: list[str],
    driver_indices: list[tuple[int, str]],
    lag_steps: list[int],
    representation: str,
) -> np.ndarray:
    """Transform a single causal window ``(L, F)`` into a 1D tabular vector."""
    win_len = window.shape[0]
    if representation == "flatten":
        return window.ravel().astype(np.float64, copy=False)

    parts: list[np.ndarray] = [window[-1]]  # Full F features at anchor day t

    valid_lags = [k for k in lag_steps if 1 <= k < win_len]
    if valid_lags:
        lag_vals = np.array(
            [window[-1 - k, col_idx] for k in valid_lags for col_idx, _ in driver_indices],
            dtype=np.float64,
        )
        parts.append(lag_vals)

    # Causal rolling statistics over [t - L + 1, t] for key drivers
    drv_cols = [col_idx for col_idx, _ in driver_indices]
    drv_slice = window[:, drv_cols]
    parts.append(np.mean(drv_slice, axis=0))
    parts.append(np.std(drv_slice, axis=0))
    parts.append(np.min(drv_slice, axis=0))
    parts.append(np.max(drv_slice, axis=0))
    parts.append(drv_slice[-1] - drv_slice[0])

    return np.concatenate(parts).astype(np.float64, copy=False)


def _build_tabular_feature_names(
    window_size: int,
    base_feature_names: list[str],
    driver_indices: list[tuple[int, str]],
    lag_steps: list[int],
    representation: str,
) -> list[str]:
    """Generate deterministic column names matching ``_featurize_window``."""
    if representation == "flatten":
        return [
            f"{col}_t_minus_{window_size - 1 - step}"
            for step in range(window_size)
            for col in base_feature_names
        ]

    names = list(base_feature_names)
    valid_lags = [k for k in lag_steps if 1 <= k < window_size]
    for k in valid_lags:
        for _, col in driver_indices:
            names.append(f"{col}_lag{k}")

    for stat_name in ("win_mean", "win_std", "win_min", "win_max", "win_delta"):
        for _, col in driver_indices:
            names.append(f"{col}_{stat_name}_L{window_size}")
    return names


def build_tabular_sliding_windows(
    X_train: np.ndarray,
    X_val: np.ndarray,
    X_test: np.ndarray,
    y_train_scaled: np.ndarray,
    y_val_scaled: np.ndarray,
    y_test_scaled: np.ndarray,
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    base_feature_names: list[str],
    window_size: int = 20,
    representation: str = "summary_plus_lags",
    lag_steps: list[int] | None = None,
    price_col: str = "hpg_close",
    target_col: str = "target_next_close",
) -> TabularWindowDataset:
    """Build strictly causal 2D tabular sliding-window datasets across Train/Val/Test.

    For each anchor index ``t``, only scaled features in ``[t - L + 1, t]`` are
    aggregated so zero future information leaks into any sample.

    Args:
        X_train: Scaled feature matrix for Train ``(N_tr, F)``.
        X_val: Scaled feature matrix for Validation ``(N_va, F)``.
        X_test: Scaled feature matrix for Test ``(N_te, F)``.
        y_train_scaled: Scaled Train targets ``(N_tr,)``.
        y_val_scaled: Scaled Validation targets ``(N_va,)``.
        y_test_scaled: Scaled Test targets ``(N_te,)``.
        train_df: Raw Train DataFrame with ``trade_date``, ``price_col``, ``target_col``.
        val_df: Raw Validation DataFrame.
        test_df: Raw Test DataFrame.
        base_feature_names: List of ``F`` feature column names.
        window_size: Historical look-back length ``L``.
        representation: ``'summary_plus_lags'`` (default) or ``'flatten'``.
        lag_steps: Lag offsets inside window ``L`` (default ``[1, 2, 3, 5]``).
        price_col: Raw VND closing price column (default ``'hpg_close'``).
        target_col: Raw VND next-day target column (default ``'target_next_close'``).

    Returns:
        :class:`TabularWindowDataset` aligned 1-to-1 with Validation and Test dates.
    """
    rep = representation.strip().lower()
    if rep not in {"summary_plus_lags", "flatten"}:
        raise ValueError(f"Unsupported representation '{representation}'.")

    lags = list(lag_steps) if lag_steps is not None else [1, 2, 3, 5]
    X_all = np.vstack([X_train, X_val, X_test]).astype(np.float64, copy=False)
    y_scaled_all = np.concatenate([y_train_scaled, y_val_scaled, y_test_scaled]).astype(
        np.float64, copy=False
    )

    combined_df = pd.concat([train_df, val_df, test_df], axis=0, ignore_index=True)
    raw_targets = combined_df[target_col].to_numpy(dtype=np.float64)
    current_closes = combined_df[price_col].to_numpy(dtype=np.float64)
    dates_all = pd.to_datetime(combined_df["trade_date"]).dt.strftime("%Y-%m-%d").to_numpy(dtype=str)

    train_end = len(X_train)
    val_end = train_end + len(X_val)
    n_total = len(X_all)

    if not (2 <= window_size <= train_end < val_end < n_total):
        raise ValueError(
            f"Invalid window/split dimensions: L={window_size}, train_end={train_end}, "
            f"val_end={val_end}, total={n_total}."
        )

    driver_indices = _resolve_driver_indices(base_feature_names)
    tab_feature_names = _build_tabular_feature_names(
        window_size=window_size,
        base_feature_names=base_feature_names,
        driver_indices=driver_indices,
        lag_steps=lags,
        representation=rep,
    )

    def _collect(indices: list[int]) -> np.ndarray:
        mat = np.empty((len(indices), len(tab_feature_names)), dtype=np.float64)
        for pos, anchor in enumerate(indices):
            win = X_all[anchor - window_size + 1 : anchor + 1]
            mat[pos] = _featurize_window(
                win,
                base_feature_names=base_feature_names,
                driver_indices=driver_indices,
                lag_steps=lags,
                representation=rep,
            )
        return mat

    train_idx = list(range(window_size - 1, train_end))
    val_idx = list(range(train_end, val_end))
    test_idx = list(range(val_end, n_total))

    X_tr_tab = _collect(train_idx)
    X_va_tab = _collect(val_idx)
    X_te_tab = _collect(test_idx)

    for arr_name, arr in (("X_train", X_tr_tab), ("X_val", X_va_tab), ("X_test", X_te_tab)):
        if not np.isfinite(arr).all():
            raise ValueError(f"Non-finite values detected in tabular {arr_name}.")

    return TabularWindowDataset(
        window_size=int(window_size),
        feature_names=tab_feature_names,
        X_train=X_tr_tab,
        X_val=X_va_tab,
        X_test=X_te_tab,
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


def build_ml_baseline_regressors(
    ml_cfg: dict[str, Any],
    seed: int = 42,
) -> tuple[dict[str, Any], dict[str, str]]:
    """Instantiate SVR, RandomForest, and XGBoost regressors from YAML configuration.

    Args:
        ml_cfg: ``baselines.ml_params`` section from ``models_config.yaml``.
        seed: Global deterministic seed (default ``42``).

    Returns:
        Tuple of ``(models_dict, backend_names_dict)``.
    """
    svr_cfg = ml_cfg.get("svr", {})
    rf_cfg = ml_cfg.get("random_forest", {})
    xgb_cfg = ml_cfg.get("xgboost", {})

    models: dict[str, Any] = {
        "SVR": SVR(
            kernel=str(svr_cfg.get("kernel", "rbf")),
            C=float(svr_cfg.get("C", 10.0)),
            epsilon=float(svr_cfg.get("epsilon", 0.01)),
            gamma=svr_cfg.get("gamma", "scale"),
        ),
        "RandomForest": RandomForestRegressor(
            n_estimators=int(rf_cfg.get("n_estimators", 300)),
            max_depth=int(rf_cfg.get("max_depth", 8)),
            min_samples_split=int(rf_cfg.get("min_samples_split", 10)),
            min_samples_leaf=int(rf_cfg.get("min_samples_leaf", 5)),
            max_features=rf_cfg.get("max_features", "sqrt"),
            random_state=seed,
            n_jobs=1,
        ),
    }
    backends: dict[str, str] = {
        "SVR": "sklearn.svm.SVR",
        "RandomForest": "sklearn.ensemble.RandomForestRegressor",
    }

    try:
        from xgboost import XGBRegressor

        models["XGBoost"] = XGBRegressor(
            n_estimators=int(xgb_cfg.get("n_estimators", 300)),
            learning_rate=float(xgb_cfg.get("learning_rate", 0.03)),
            max_depth=int(xgb_cfg.get("max_depth", 4)),
            subsample=float(xgb_cfg.get("subsample", 0.8)),
            colsample_bytree=float(xgb_cfg.get("colsample_bytree", 0.8)),
            reg_alpha=float(xgb_cfg.get("reg_alpha", 0.1)),
            reg_lambda=float(xgb_cfg.get("reg_lambda", 1.0)),
            min_child_weight=int(xgb_cfg.get("min_child_weight", 5)),
            random_state=seed,
            n_jobs=1,
        )
        backends["XGBoost"] = "xgboost.XGBRegressor"
    except ImportError:
        logger.warning(
            "xgboost package is not installed; falling back to "
            "sklearn.ensemble.GradientBoostingRegressor for the XGBoost baseline slot."
        )
        models["XGBoost"] = GradientBoostingRegressor(
            n_estimators=int(xgb_cfg.get("n_estimators", 300)),
            learning_rate=float(xgb_cfg.get("learning_rate", 0.03)),
            max_depth=int(xgb_cfg.get("max_depth", 4)),
            subsample=float(xgb_cfg.get("subsample", 0.8)),
            min_samples_leaf=int(xgb_cfg.get("min_child_weight", 5)),
            random_state=seed,
        )
        backends["XGBoost"] = "sklearn.ensemble.GradientBoostingRegressor (fallback)"

    return models, backends


def _extract_ml_feature_importance(
    model_name: str,
    model: Any,
    feature_names: list[str],
    X_val: np.ndarray,
    y_val_scaled: np.ndarray,
    seed: int,
) -> pd.DataFrame:
    """Extract normalized feature importance scores (native or permutation-based)."""
    if hasattr(model, "feature_importances_"):
        raw_imp = np.asarray(model.feature_importances_, dtype=np.float64)
        method = "impurity_gain"
    else:
        perm = permutation_importance(
            model,
            X_val,
            y_val_scaled,
            n_repeats=5,
            random_state=seed,
            scoring="neg_mean_squared_error",
            n_jobs=1,
        )
        raw_imp = np.maximum(np.asarray(perm.importances_mean, dtype=np.float64), 0.0)
        method = "permutation_val"

    total = float(np.sum(raw_imp))
    norm_imp = raw_imp / total if total > 1e-12 else raw_imp

    return (
        pd.DataFrame(
            {
                "model": model_name,
                "feature": feature_names,
                "importance": norm_imp,
                "importance_method": method,
            }
        )
        .sort_values("importance", ascending=False)
        .reset_index(drop=True)
    )


def run_ml_baselines(
    split_artifacts: dict[str, Any],
    models_cfg: dict[str, Any],
    seed: int = 42,
) -> MLBaselineResult:
    """Train and evaluate SVR, RandomForest, and XGBoost across look-back windows.

    All models are trained strictly on Train, their optimal look-back window ``L*`` is
    selected strictly on Validation RMSE (zero Test leakage), and predictions are
    inverse-transformed to VND via ``scaler_y`` before metric calculation.

    Args:
        split_artifacts: Dictionary returned by :func:`src.features.splitter.load_split_artifacts`.
        models_cfg: Loaded configuration dictionary from ``configs/models_config.yaml``.
        seed: Global deterministic random seed (default ``42``).

    Returns:
        :class:`MLBaselineResult` with validation grid, test metrics, predictions,
        trained models, and feature importances.
    """
    baselines_cfg = models_cfg.get("baselines", {})
    eval_cfg = baselines_cfg.get("evaluation", {})
    ml_cfg = baselines_cfg.get("ml_params", {})
    threshold = float(eval_cfg.get("direction_threshold", 0.005))

    lookback_windows = [int(w) for w in ml_cfg.get("lookback_windows", [10, 20, 60])]
    representation = str(ml_cfg.get("representation", "summary_plus_lags"))
    lag_steps = [int(k) for k in ml_cfg.get("lag_steps", [1, 2, 3, 5])]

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

    X_train = train_scaled[base_feature_names].to_numpy(dtype=np.float64)
    X_val = val_scaled[base_feature_names].to_numpy(dtype=np.float64)
    X_test = test_scaled[base_feature_names].to_numpy(dtype=np.float64)

    y_train_scaled = train_scaled["target_next_close_scaled"].to_numpy(dtype=np.float64)
    y_val_scaled = val_scaled["target_next_close_scaled"].to_numpy(dtype=np.float64)
    y_test_scaled = test_scaled["target_next_close_scaled"].to_numpy(dtype=np.float64)

    grid_rows: list[dict[str, Any]] = []
    candidates_by_model: dict[str, list[dict[str, Any]]] = {}
    backends_map: dict[str, str] = {}

    for win_len in lookback_windows:
        tab_ds = build_tabular_sliding_windows(
            X_train=X_train,
            X_val=X_val,
            X_test=X_test,
            y_train_scaled=y_train_scaled,
            y_val_scaled=y_val_scaled,
            y_test_scaled=y_test_scaled,
            train_df=train_raw,
            val_df=val_raw,
            test_df=test_raw,
            base_feature_names=base_feature_names,
            window_size=win_len,
            representation=representation,
            lag_steps=lag_steps,
            price_col=price_col,
            target_col=target_col,
        )
        models, backends = build_ml_baseline_regressors(ml_cfg=ml_cfg, seed=seed)
        backends_map.update(backends)

        for model_name, estimator in models.items():
            t0 = time.perf_counter()
            estimator.fit(tab_ds.X_train, tab_ds.y_train_scaled)
            fit_sec = time.perf_counter() - t0

            val_pred_scaled = estimator.predict(tab_ds.X_val)
            val_pred_vnd = inverse_transform_target(scaler_y, val_pred_scaled)
            val_metrics = evaluate_hpg_forecast(
                tab_ds.val_current_close,
                tab_ds.y_val_raw,
                val_pred_vnd,
                threshold=threshold,
            )

            test_pred_scaled = estimator.predict(tab_ds.X_test)
            test_pred_vnd = inverse_transform_target(scaler_y, test_pred_scaled)
            test_metrics = evaluate_hpg_forecast(
                tab_ds.test_current_close,
                tab_ds.y_test_raw,
                test_pred_vnd,
                threshold=threshold,
            )

            grid_rows.append(
                {
                    "model": model_name,
                    "backend": backends[model_name],
                    "window_size": win_len,
                    "n_tabular_features": len(tab_ds.feature_names),
                    "fit_sec": float(fit_sec),
                    "val_rmse": val_metrics["rmse"],
                    "val_mae": val_metrics["mae"],
                    "val_mape": val_metrics["mape"],
                    "val_r2": val_metrics["r2"],
                    "val_da_3class": val_metrics["da_3class"],
                    "val_da_binary": val_metrics["da_binary"],
                    "val_f1_macro": val_metrics["f1_macro"],
                    "val_mcc": val_metrics["mcc"],
                }
            )

            candidates_by_model.setdefault(model_name, []).append(
                {
                    "window_size": win_len,
                    "estimator": estimator,
                    "tab_ds": tab_ds,
                    "fit_sec": float(fit_sec),
                    "val_metrics": val_metrics,
                    "test_metrics": test_metrics,
                    "val_pred_vnd": val_pred_vnd,
                    "test_pred_vnd": test_pred_vnd,
                }
            )

    lookback_grid_df = (
        pd.DataFrame(grid_rows)
        .sort_values(["model", "val_rmse"], ascending=[True, True])
        .reset_index(drop=True)
    )

    val_rows: list[dict[str, Any]] = []
    test_rows: list[dict[str, Any]] = []
    val_preds: dict[str, np.ndarray] = {}
    test_preds: dict[str, np.ndarray] = {}
    best_lookbacks: dict[str, int] = {}
    best_models: dict[str, Any] = {}
    imp_frames: list[pd.DataFrame] = []

    for model_name, runs in candidates_by_model.items():
        # Strictly select best look-back L* by lowest Validation RMSE (no Test leakage)
        best_run = min(runs, key=lambda r: r["val_metrics"]["rmse"])
        best_L = int(best_run["window_size"])
        best_lookbacks[model_name] = best_L
        best_models[model_name] = best_run["estimator"]
        val_preds[model_name] = best_run["val_pred_vnd"]
        test_preds[model_name] = best_run["test_pred_vnd"]

        logger.info(
            "Selected best look-back for %-12s: L*=%2d | Val_RMSE=%.2f VND | Test_RMSE=%.2f VND",
            model_name,
            best_L,
            best_run["val_metrics"]["rmse"],
            best_run["test_metrics"]["rmse"],
        )

        val_rows.append(
            {
                "model": model_name,
                "family": "Classical ML",
                "order": f"L={best_L} ({backends_map[model_name]})",
                "elapsed_sec": best_run["fit_sec"],
                **best_run["val_metrics"],
            }
        )
        test_rows.append(
            {
                "model": model_name,
                "family": "Classical ML",
                "order": f"L={best_L} ({backends_map[model_name]})",
                "elapsed_sec": best_run["fit_sec"],
                **best_run["test_metrics"],
            }
        )

        imp_df = _extract_ml_feature_importance(
            model_name=model_name,
            model=best_run["estimator"],
            feature_names=best_run["tab_ds"].feature_names,
            X_val=best_run["tab_ds"].X_val,
            y_val_scaled=best_run["tab_ds"].y_val_scaled,
            seed=seed,
        )
        imp_frames.append(imp_df)

    feature_importance_df = (
        pd.concat(imp_frames, axis=0, ignore_index=True) if imp_frames else pd.DataFrame()
    )

    return MLBaselineResult(
        lookback_grid_df=lookback_grid_df,
        val_metrics_df=pd.DataFrame(val_rows),
        test_metrics_df=pd.DataFrame(test_rows),
        val_predictions=val_preds,
        test_predictions=test_preds,
        best_lookbacks=best_lookbacks,
        best_models=best_models,
        model_backends=backends_map,
        feature_importance_df=feature_importance_df,
    )
