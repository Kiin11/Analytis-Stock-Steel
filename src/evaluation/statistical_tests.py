"""Statistical significance tests for forecast comparison (Diebold-Mariano Test)."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats


def diebold_mariano_test(
    y_true: np.ndarray,
    y_pred_model: np.ndarray,
    y_pred_benchmark: np.ndarray,
    h: int = 1,
    power: int = 2,
) -> dict[str, float | bool]:
    """Run the Harvey-Leybourne-Newbold modified Diebold-Mariano (DM) test.

    Tests the null hypothesis that ``y_pred_model`` and ``y_pred_benchmark`` have
    equal expected forecast loss ``L(e) = |e|^power``. A negative DM statistic
    indicates that ``y_pred_model`` achieves lower loss than ``y_pred_benchmark``.

    Args:
        y_true: 1D array of actual target values.
        y_pred_model: 1D array of candidate model predictions.
        y_pred_benchmark: 1D array of benchmark model predictions.
        h: Forecast horizon in steps (default ``1``).
        power: Loss exponent (``2`` for squared error, ``1`` for absolute error).

    Returns:
        Dictionary containing ``dm_stat``, ``p_value_two_sided``,
        ``p_value_model_better`` (one-sided test H1: model loss < benchmark loss),
        ``mean_loss_diff``, and ``significant_05``.
    """
    actual = np.asarray(y_true, dtype=float).ravel()
    pred_m = np.asarray(y_pred_model, dtype=float).ravel()
    pred_b = np.asarray(y_pred_benchmark, dtype=float).ravel()

    if not (actual.shape == pred_m.shape == pred_b.shape):
        raise ValueError(
            f"Array shape mismatch: actual={actual.shape}, model={pred_m.shape}, "
            f"benchmark={pred_b.shape}."
        )
    if h < 1:
        raise ValueError(f"Forecast horizon h must be >= 1, got {h}.")

    n = len(actual)
    if n < 5:
        raise ValueError(f"At least 5 observations required for DM test, got {n}.")

    err_m = actual - pred_m
    err_b = actual - pred_b
    loss_diff = (np.abs(err_m) ** power) - (np.abs(err_b) ** power)
    d_mean = float(np.mean(loss_diff))

    centered = loss_diff - d_mean
    gamma_0 = float(np.dot(centered, centered) / n)
    var_d = gamma_0
    for lag in range(1, h):
        gamma_k = float(np.dot(centered[lag:], centered[:-lag]) / n)
        weight = 1.0 - (lag / h)
        var_d += 2.0 * weight * gamma_k

    # Guard against near-zero or slightly negative finite-sample HAC variance estimates.
    if var_d <= 1e-18:
        return {
            "dm_stat": 0.0,
            "p_value_two_sided": 1.0,
            "p_value_model_better": 0.5,
            "mean_loss_diff": d_mean,
            "significant_05": False,
        }

    dm_raw = d_mean / np.sqrt(var_d / n)
    hln_correction = np.sqrt((n + 1.0 - 2.0 * h + (h * (h - 1.0) / n)) / n)
    dm_stat = float(dm_raw * hln_correction)

    p_two = float(2.0 * stats.t.sf(np.abs(dm_stat), df=n - 1))
    # H1: model has strictly smaller loss -> d_mean < 0 -> left-tail CDF
    p_better = float(stats.t.cdf(dm_stat, df=n - 1))

    return {
        "dm_stat": dm_stat,
        "p_value_two_sided": p_two,
        "p_value_model_better": p_better,
        "mean_loss_diff": d_mean,
        "significant_05": bool(p_two < 0.05),
    }


def pesaran_timmermann_test(
    current_close_vnd: np.ndarray,
    y_true_vnd: np.ndarray,
    y_pred_vnd: np.ndarray,
    threshold: float = 0.0,
) -> dict[str, float | bool]:
    """Run the Pesaran-Timmermann (1992) non-parametric directional predictability test.

    Args:
        current_close_vnd: 1D array of anchor closing prices ``P_t`` in VND.
        y_true_vnd: 1D array of actual next-session prices ``P_{t+1}`` in VND.
        y_pred_vnd: 1D array of predicted next-session prices in VND.
        threshold: Return cutoff defining positive direction (default ``0.0``).

    Returns:
        Dictionary with ``pt_stat``, ``p_value``, ``hit_rate``, ``expected_hit_rate``,
        and ``significant_05``.
    """
    curr = np.asarray(current_close_vnd, dtype=float).ravel()
    actual = np.asarray(y_true_vnd, dtype=float).ravel()
    pred = np.asarray(y_pred_vnd, dtype=float).ravel()

    if not (curr.shape == actual.shape == pred.shape):
        raise ValueError(
            f"Array shape mismatch: curr={curr.shape}, actual={actual.shape}, pred={pred.shape}."
        )
    n = len(curr)
    if n < 5:
        raise ValueError(f"At least 5 observations required for PT test, got {n}.")

    safe_curr = np.where(np.abs(curr) < 1e-8, 1e-8, curr)
    y_pos = ((actual - curr) / safe_curr > threshold).astype(float)
    x_pos = ((pred - curr) / safe_curr > threshold).astype(float)

    p_hat = float(np.mean(y_pos == x_pos))
    p_y = float(np.mean(y_pos))
    p_x = float(np.mean(x_pos))
    p_star = p_y * p_x + (1.0 - p_y) * (1.0 - p_x)

    var_p = (p_star * (1.0 - p_star)) / n
    term_y = ((2.0 * p_y - 1.0) ** 2) * (p_x * (1.0 - p_x)) / n
    term_x = ((2.0 * p_x - 1.0) ** 2) * (p_y * (1.0 - p_y)) / n
    term_xy = (4.0 * p_y * p_x * (1.0 - p_y) * (1.0 - p_x)) / (n**2)
    var_p_star = term_y + term_x + term_xy

    denom_var = var_p - var_p_star
    if denom_var <= 1e-18:
        return {
            "pt_stat": 0.0,
            "p_value": 1.0,
            "hit_rate": p_hat,
            "expected_hit_rate": p_star,
            "significant_05": False,
        }

    pt_stat = float((p_hat - p_star) / np.sqrt(denom_var))
    p_value = float(2.0 * stats.norm.sf(np.abs(pt_stat)))
    return {
        "pt_stat": pt_stat,
        "p_value": p_value,
        "hit_rate": p_hat,
        "expected_hit_rate": p_star,
        "significant_05": bool(p_value < 0.05),
    }


def build_dm_comparison_table(
    y_true_vnd: np.ndarray,
    model_predictions: dict[str, np.ndarray],
    reference_models: list[str],
    h: int = 1,
) -> pd.DataFrame:
    """Compute Harvey-Leybourne-Newbold DM tests comparing references against all candidates.

    Tests each ``reference_model`` (as the proposed model) against every candidate model
    under both squared-error loss (``power=2``, MSE) and absolute-error loss (``power=1``, MAE).
    Negative ``dm_stat`` indicates the reference model achieves lower error than the candidate.

    Args:
        y_true_vnd: 1D array of actual target prices in VND.
        model_predictions: Mapping from model name to 1D VND forecast array.
        reference_models: List of proposed reference model names present in ``model_predictions``.
        h: Forecast horizon in sessions (default ``1``).

    Returns:
        DataFrame with DM statistics, two-sided and one-sided p-values, and significance flags.
    """
    y_true = np.asarray(y_true_vnd, dtype=float).ravel()
    rows: list[dict[str, float | bool | str]] = []

    for ref_name in reference_models:
        if ref_name not in model_predictions:
            raise KeyError(f"Reference model '{ref_name}' missing from model_predictions.")
        ref_pred = np.asarray(model_predictions[ref_name], dtype=float).ravel()

        for cand_name, cand_arr in model_predictions.items():
            cand_pred = np.asarray(cand_arr, dtype=float).ravel()
            dm_mse = diebold_mariano_test(y_true, ref_pred, cand_pred, h=h, power=2)
            dm_mae = diebold_mariano_test(y_true, ref_pred, cand_pred, h=h, power=1)
            rows.append(
                {
                    "reference_model": ref_name,
                    "candidate_model": cand_name,
                    "dm_stat_mse": float(dm_mse["dm_stat"]),
                    "p_value_two_sided_mse": float(dm_mse["p_value_two_sided"]),
                    "p_value_ref_better_mse": float(dm_mse["p_value_model_better"]),
                    "significant_05_mse": bool(dm_mse["significant_05"]),
                    "dm_stat_mae": float(dm_mae["dm_stat"]),
                    "p_value_two_sided_mae": float(dm_mae["p_value_two_sided"]),
                    "p_value_ref_better_mae": float(dm_mae["p_value_model_better"]),
                    "significant_05_mae": bool(dm_mae["significant_05"]),
                }
            )

    return pd.DataFrame(rows)
