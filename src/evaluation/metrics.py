"""Classification, price regression, and 3-class directional evaluation metrics."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    matthews_corrcoef,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    r2_score,
    recall_score,
    roc_auc_score,
)


def evaluate_classification(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_proba: np.ndarray | None = None,
) -> dict[str, float]:
    """Compute standard binary classification metrics for trend forecasting."""
    y_true_arr = np.asarray(y_true, dtype=int)
    y_pred_arr = np.asarray(y_pred, dtype=int)

    metrics = {
        "accuracy": float(accuracy_score(y_true_arr, y_pred_arr)),
        "precision": float(precision_score(y_true_arr, y_pred_arr, zero_division=0)),
        "recall": float(recall_score(y_true_arr, y_pred_arr, zero_division=0)),
        "f1": float(f1_score(y_true_arr, y_pred_arr, zero_division=0)),
    }

    if y_proba is not None and len(np.unique(y_true_arr)) > 1:
        metrics["roc_auc"] = float(roc_auc_score(y_true_arr, y_proba))
    else:
        metrics["roc_auc"] = 0.5

    return metrics


def evaluate_price_regression(
    y_true_price: np.ndarray,
    y_pred_price: np.ndarray,
    current_close: np.ndarray | None = None,
) -> dict[str, float]:
    """Compute price forecasting metrics: MAE, RMSE, MAPE (%), R2, and Directional Accuracy."""
    y_true = np.asarray(y_true_price, dtype=float)
    y_pred = np.asarray(y_pred_price, dtype=float)

    mae = float(mean_absolute_error(y_true, y_pred))
    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    safe_true = np.where(np.abs(y_true) < 1e-8, 1e-8, y_true)
    mape = float(np.mean(np.abs((y_true - y_pred) / safe_true)) * 100.0)
    r2 = float(r2_score(y_true, y_pred))

    metrics = {
        "mae": mae,
        "rmse": rmse,
        "mape": mape,
        "r2": r2,
    }

    if current_close is not None:
        curr = np.asarray(current_close, dtype=float)
        true_dir = (y_true - curr) > 0
        pred_dir = (y_pred - curr) > 0
        metrics["directional_accuracy"] = float(np.mean(true_dir == pred_dir))

    return metrics


def compute_regression_metrics(
    y_true_vnd: np.ndarray,
    y_pred_vnd: np.ndarray,
) -> dict[str, float]:
    """Compute regression error metrics (RMSE, MAE, MAPE %, R2) in VND units.

    Args:
        y_true_vnd: 1D array of actual target prices in VND.
        y_pred_vnd: 1D array of predicted prices in VND (inverse-transformed).

    Returns:
        Dictionary containing ``rmse``, ``mae``, ``mape``, and ``r2``.
    """
    y_true = np.asarray(y_true_vnd, dtype=float).ravel()
    y_pred = np.asarray(y_pred_vnd, dtype=float).ravel()
    if y_true.shape != y_pred.shape:
        raise ValueError(f"Shape mismatch: y_true {y_true.shape} vs y_pred {y_pred.shape}.")

    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    mae = float(mean_absolute_error(y_true, y_pred))
    safe_true = np.where(np.abs(y_true) < 1e-8, 1e-8, y_true)
    mape = float(np.mean(np.abs((y_true - y_pred) / safe_true)) * 100.0)
    r2 = float(r2_score(y_true, y_pred))

    return {
        "rmse": rmse,
        "mae": mae,
        "mape": mape,
        "r2": r2,
    }


def classify_direction_3class(
    current_close_vnd: np.ndarray,
    target_close_vnd: np.ndarray,
    threshold: float = 0.005,
) -> np.ndarray:
    """Classify price moves into 3 directional classes using a +/- threshold.

    Args:
        current_close_vnd: 1D array of anchor closing prices ``P_t`` in VND.
        target_close_vnd: 1D array of next-session closing prices ``P_{t+1}`` in VND.
        threshold: Relative return threshold (default ``0.005`` = 0.5%).

    Returns:
        1D integer array with values ``+1`` (Up), ``0`` (Sideways), and ``-1`` (Down).
    """
    curr = np.asarray(current_close_vnd, dtype=float).ravel()
    targ = np.asarray(target_close_vnd, dtype=float).ravel()
    if curr.shape != targ.shape:
        raise ValueError(f"Shape mismatch: current {curr.shape} vs target {targ.shape}.")

    safe_curr = np.where(np.abs(curr) < 1e-8, 1e-8, curr)
    rel_ret = (targ - curr) / safe_curr
    return np.where(rel_ret > threshold, 1, np.where(rel_ret < -threshold, -1, 0)).astype(int)


def compute_directional_metrics(
    current_close_vnd: np.ndarray,
    y_true_vnd: np.ndarray,
    y_pred_vnd: np.ndarray,
    threshold: float = 0.005,
) -> dict[str, float]:
    """Compute directional accuracy, F1-Score, and MCC from price forecasts.

    Args:
        current_close_vnd: 1D array of anchor closing prices ``P_t`` in VND.
        y_true_vnd: 1D array of actual next-session prices in VND.
        y_pred_vnd: 1D array of predicted next-session prices in VND.
        threshold: Threshold for 3-class directional labeling (default ``0.005``).

    Returns:
        Dictionary with ``da_3class``, ``da_binary``, ``f1_macro``, ``f1_weighted``,
        and ``mcc``.
    """
    curr = np.asarray(current_close_vnd, dtype=float).ravel()
    y_true = np.asarray(y_true_vnd, dtype=float).ravel()
    y_pred = np.asarray(y_pred_vnd, dtype=float).ravel()

    true_3c = classify_direction_3class(curr, y_true, threshold=threshold)
    pred_3c = classify_direction_3class(curr, y_pred, threshold=threshold)

    da_3class = float(np.mean(true_3c == pred_3c))
    f1_macro = float(f1_score(true_3c, pred_3c, average="macro", zero_division=0))
    f1_weighted = float(f1_score(true_3c, pred_3c, average="weighted", zero_division=0))
    mcc = float(matthews_corrcoef(true_3c, pred_3c)) if len(np.unique(true_3c)) > 1 else 0.0

    true_bin = (y_true > curr).astype(int)
    pred_bin = (y_pred > curr).astype(int)
    da_binary = float(np.mean(true_bin == pred_bin))

    return {
        "da_3class": da_3class,
        "da_binary": da_binary,
        "f1_macro": f1_macro,
        "f1_weighted": f1_weighted,
        "mcc": mcc,
    }


def evaluate_hpg_forecast(
    current_close_vnd: np.ndarray,
    y_true_vnd: np.ndarray,
    y_pred_vnd: np.ndarray,
    threshold: float = 0.005,
) -> dict[str, float]:
    """Evaluate next-day HPG forecasts across both regression and directional metrics.

    Args:
        current_close_vnd: 1D array of anchor closing prices ``P_t`` in VND.
        y_true_vnd: 1D array of actual next-session prices in VND.
        y_pred_vnd: 1D array of predicted next-session prices in VND.
        threshold: Threshold for 3-class directional classification (default ``0.005``).

    Returns:
        Combined dictionary of regression and directional evaluation metrics.
    """
    reg_metrics = compute_regression_metrics(y_true_vnd=y_true_vnd, y_pred_vnd=y_pred_vnd)
    dir_metrics = compute_directional_metrics(
        current_close_vnd=current_close_vnd,
        y_true_vnd=y_true_vnd,
        y_pred_vnd=y_pred_vnd,
        threshold=threshold,
    )
    return {**reg_metrics, **dir_metrics}


def verify_vnd_price_scale(
    prices_vnd: np.ndarray,
    min_vnd: float = 1000.0,
    label: str = "prices",
) -> None:
    """Verify that price arrays have been inverse-transformed to VND units.

    Args:
        prices_vnd: 1D array of prices or forecasts.
        min_vnd: Minimum valid VND price threshold (default ``1000.0``).
        label: Descriptive name for error messages.

    Raises:
        ValueError: If array is empty, contains non-finite values, or falls below ``min_vnd``.
    """
    arr = np.asarray(prices_vnd, dtype=float).ravel()
    if arr.size == 0:
        raise ValueError(f"{label} array must not be empty.")
    if not np.isfinite(arr).all():
        raise ValueError(f"{label} contains NaN or Inf values.")
    min_val = float(arr.min())
    if min_val < min_vnd:
        raise ValueError(
            f"{label} appears not to be in VND units (min={min_val:.4f} < {min_vnd:.1f}). "
            "Ensure inverse_transform() was applied."
        )


def build_model_evaluation_table(
    predictions_dict: dict[str, np.ndarray],
    current_close_vnd: np.ndarray,
    y_true_vnd: np.ndarray,
    threshold: float = 0.005,
    min_vnd: float = 1000.0,
) -> pd.DataFrame:
    """Evaluate all candidate models on regression and directional metrics in VND.

    Args:
        predictions_dict: Mapping from model name to 1D VND forecast array.
        current_close_vnd: 1D array of anchor closing prices ``P_t`` in VND.
        y_true_vnd: 1D array of actual next-session closing prices ``P_{t+1}`` in VND.
        threshold: Return threshold for 3-class directional labels (default ``0.005``).
        min_vnd: Minimum valid VND price threshold for scale sanity check.

    Returns:
        DataFrame sorted by ``rmse`` ascending containing regression, directional,
        and predicted class count columns.
    """
    verify_vnd_price_scale(current_close_vnd, min_vnd=min_vnd, label="current_close_vnd")
    verify_vnd_price_scale(y_true_vnd, min_vnd=min_vnd, label="y_true_vnd")

    curr = np.asarray(current_close_vnd, dtype=float).ravel()
    y_true = np.asarray(y_true_vnd, dtype=float).ravel()

    rows: list[dict[str, float | int | str]] = []
    for model_name, pred_arr in predictions_dict.items():
        pred = np.asarray(pred_arr, dtype=float).ravel()
        verify_vnd_price_scale(pred, min_vnd=min_vnd, label=f"pred_{model_name}")
        metrics = evaluate_hpg_forecast(
            current_close_vnd=curr,
            y_true_vnd=y_true,
            y_pred_vnd=pred,
            threshold=threshold,
        )
        pred_3c = classify_direction_3class(curr, pred, threshold=threshold)
        rows.append(
            {
                "model": model_name,
                **metrics,
                "pred_up_count": int((pred_3c == 1).sum()),
                "pred_sideways_count": int((pred_3c == 0).sum()),
                "pred_down_count": int((pred_3c == -1).sum()),
            }
        )

    return pd.DataFrame(rows).sort_values("rmse", ascending=True).reset_index(drop=True)
