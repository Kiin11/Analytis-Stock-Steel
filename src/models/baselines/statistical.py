"""Classical statistical time-series baselines: ARIMA, SARIMA, and Naive Random Walk."""

from __future__ import annotations

import time
import warnings
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from statsmodels.tools.sm_exceptions import ConvergenceWarning
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tsa.statespace.sarimax import SARIMAX

from src.evaluation.metrics import evaluate_hpg_forecast
from src.utils.logger import get_logger

logger = get_logger(__name__)


@dataclass
class StatisticalBaselineResult:
    """Container for statistical baseline order selection, metrics, and predictions."""

    val_metrics_df: pd.DataFrame
    test_metrics_df: pd.DataFrame
    val_predictions: dict[str, np.ndarray]
    test_predictions: dict[str, np.ndarray]
    arima_grid_df: pd.DataFrame
    sarima_grid_df: pd.DataFrame
    best_arima_order: tuple[int, int, int]
    best_sarima_order: tuple[int, int, int]
    best_sarima_seasonal_order: tuple[int, int, int, int]


def _get_ic_value(result: Any, ic: str) -> float:
    """Extract information criterion ('aic' or 'bic') from a fitted statsmodels result."""
    ic_key = ic.strip().lower()
    if ic_key == "bic":
        return float(result.bic)
    if ic_key == "hqic":
        return float(result.hqic)
    return float(result.aic)


def _resolve_effective_trend(trend: str, d: int, seasonal_d: int = 0) -> str:
    """Ensure statsmodels trend parameter is compatible with integration order ``d + D``.

    In statsmodels ``ARIMA``/``SARIMAX``, ``trend='c'`` is eliminated by ``d=1``
    differencing and raises a ValueError; ``trend='t'`` represents a constant
    drift in the first-differenced series.
    """
    total_d = int(d) + int(seasonal_d)
    key = trend.strip().lower()
    if total_d == 0:
        return key
    if total_d == 1:
        return "t" if key == "c" else key
    return "n"


def select_best_arima_order(
    train_series: np.ndarray,
    candidate_orders: list[tuple[int, int, int]],
    ic: str = "aic",
    trend: str = "c",
    maxiter: int = 200,
) -> tuple[tuple[int, int, int], pd.DataFrame]:
    """Select the optimal ARIMA(p, d, q) order strictly on the Train series.

    Args:
        train_series: 1D array of training closing prices in VND.
        candidate_orders: List of ``(p, d, q)`` tuples to evaluate.
        ic: Information criterion for model selection (``'aic'``, ``'bic'``, or ``'hqic'``).
        trend: Trend term passed to statsmodels ARIMA (``'c'`` or ``'n'``).
        maxiter: Maximum optimizer iterations during MLE fitting.

    Returns:
        Tuple of ``(best_order, grid_results_df)``.
    """
    y_train = np.asarray(train_series, dtype=np.float64).ravel()
    if len(y_train) < 30:
        raise ValueError(f"Insufficient training observations for ARIMA: {len(y_train)}.")

    rows: list[dict[str, Any]] = []
    for order in candidate_orders:
        p, d, q = (int(order[0]), int(order[1]), int(order[2]))
        effective_trend = _resolve_effective_trend(trend, d=d, seasonal_d=0)
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", UserWarning)
                warnings.simplefilter("ignore", ConvergenceWarning)
                model = ARIMA(
                    y_train,
                    order=(p, d, q),
                    trend=effective_trend,
                    enforce_stationarity=False,
                    enforce_invertibility=False,
                )
                fitted = model.fit(method_kwargs={"maxiter": int(maxiter)})
            converged = bool(getattr(fitted, "mle_retvals", {}).get("converged", True))
            rows.append(
                {
                    "order": f"({p},{d},{q})",
                    "p": p,
                    "d": d,
                    "q": q,
                    "aic": float(fitted.aic),
                    "bic": float(fitted.bic),
                    "hqic": float(fitted.hqic),
                    "llf": float(fitted.llf),
                    "converged": converged,
                    "selection_score": _get_ic_value(fitted, ic),
                    "status": "ok",
                }
            )
        except (ValueError, np.linalg.LinAlgError, RuntimeError) as exc:  # pragma: no cover - defensive fallback
            logger.warning("ARIMA(%d,%d,%d) failed during Train grid search: %s", p, d, q, exc)
            rows.append(
                {
                    "order": f"({p},{d},{q})",
                    "p": p,
                    "d": d,
                    "q": q,
                    "aic": np.inf,
                    "bic": np.inf,
                    "hqic": np.inf,
                    "llf": -np.inf,
                    "converged": False,
                    "selection_score": np.inf,
                    "status": f"error: {exc}",
                }
            )

    grid_df = pd.DataFrame(rows).sort_values("selection_score", ascending=True).reset_index(drop=True)
    valid = grid_df[np.isfinite(grid_df["selection_score"])]
    if valid.empty:
        raise RuntimeError("All candidate ARIMA orders failed to fit on Train data.")

    top = valid.iloc[0]
    best_order = (int(top["p"]), int(top["d"]), int(top["q"]))
    logger.info(
        "Selected ARIMA%s on Train (%s=%.2f, BIC=%.2f)",
        best_order,
        ic.upper(),
        top["aic"],
        top["bic"],
    )
    return best_order, grid_df


def select_best_sarima_order(
    train_series: np.ndarray,
    candidate_orders: list[tuple[int, int, int]],
    candidate_seasonal_orders: list[tuple[int, int, int, int]],
    ic: str = "aic",
    trend: str = "c",
    maxiter: int = 150,
) -> tuple[tuple[int, int, int], tuple[int, int, int, int], pd.DataFrame]:
    """Select the optimal SARIMA(p, d, q)x(P, D, Q, s) order strictly on Train.

    Args:
        train_series: 1D array of training closing prices in VND.
        candidate_orders: List of non-seasonal ``(p, d, q)`` tuples.
        candidate_seasonal_orders: List of seasonal ``(P, D, Q, s)`` tuples.
        ic: Information criterion for model selection (``'aic'``, ``'bic'``, or ``'hqic'``).
        trend: Trend term passed to statsmodels SARIMAX.
        maxiter: Maximum optimizer iterations during MLE fitting.

    Returns:
        Tuple of ``(best_order, best_seasonal_order, grid_results_df)``.
    """
    y_train = np.asarray(train_series, dtype=np.float64).ravel()
    if len(y_train) < 40:
        raise ValueError(f"Insufficient training observations for SARIMA: {len(y_train)}.")

    rows: list[dict[str, Any]] = []
    for order in candidate_orders:
        p, d, q = (int(order[0]), int(order[1]), int(order[2]))
        for s_order in candidate_seasonal_orders:
            sp, sd, sq, s_per = (
                int(s_order[0]),
                int(s_order[1]),
                int(s_order[2]),
                int(s_order[3]),
            )
            effective_trend = _resolve_effective_trend(trend, d=d, seasonal_d=sd)
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore", UserWarning)
                    warnings.simplefilter("ignore", ConvergenceWarning)
                    model = SARIMAX(
                        y_train,
                        order=(p, d, q),
                        seasonal_order=(sp, sd, sq, s_per),
                        trend=effective_trend,
                        enforce_stationarity=False,
                        enforce_invertibility=False,
                    )
                    fitted = model.fit(disp=False, maxiter=int(maxiter))
                converged = bool(getattr(fitted, "mle_retvals", {}).get("converged", True))
                rows.append(
                    {
                        "order": f"({p},{d},{q})",
                        "seasonal_order": f"({sp},{sd},{sq},{s_per})",
                        "p": p,
                        "d": d,
                        "q": q,
                        "P": sp,
                        "D": sd,
                        "Q": sq,
                        "s": s_per,
                        "aic": float(fitted.aic),
                        "bic": float(fitted.bic),
                        "hqic": float(fitted.hqic),
                        "llf": float(fitted.llf),
                        "converged": converged,
                        "selection_score": _get_ic_value(fitted, ic),
                        "status": "ok",
                    }
                )
            except (ValueError, np.linalg.LinAlgError, RuntimeError) as exc:  # pragma: no cover - defensive fallback
                logger.warning(
                    "SARIMA(%d,%d,%d)x(%d,%d,%d,%d) failed: %s",
                    p,
                    d,
                    q,
                    sp,
                    sd,
                    sq,
                    s_per,
                    exc,
                )
                rows.append(
                    {
                        "order": f"({p},{d},{q})",
                        "seasonal_order": f"({sp},{sd},{sq},{s_per})",
                        "p": p,
                        "d": d,
                        "q": q,
                        "P": sp,
                        "D": sd,
                        "Q": sq,
                        "s": s_per,
                        "aic": np.inf,
                        "bic": np.inf,
                        "hqic": np.inf,
                        "llf": -np.inf,
                        "converged": False,
                        "selection_score": np.inf,
                        "status": f"error: {exc}",
                    }
                )

    grid_df = pd.DataFrame(rows).sort_values("selection_score", ascending=True).reset_index(drop=True)
    valid = grid_df[np.isfinite(grid_df["selection_score"])]
    if valid.empty:
        raise RuntimeError("All candidate SARIMA orders failed to fit on Train data.")

    top = valid.iloc[0]
    best_order = (int(top["p"]), int(top["d"]), int(top["q"]))
    best_seasonal = (int(top["P"]), int(top["D"]), int(top["Q"]), int(top["s"]))
    logger.info(
        "Selected SARIMA%sx%s on Train (%s=%.2f, BIC=%.2f)",
        best_order,
        best_seasonal,
        ic.upper(),
        top["aic"],
        top["bic"],
    )
    return best_order, best_seasonal, grid_df


def _fit_state_space_model(
    history: np.ndarray,
    order: tuple[int, int, int],
    seasonal_order: tuple[int, int, int, int] | None,
    trend: str,
    maxiter: int,
) -> Any:
    """Fit either ARIMA or SARIMAX on a 1D historical price array."""
    seasonal_d = seasonal_order[1] if seasonal_order is not None else 0
    effective_trend = _resolve_effective_trend(trend, d=order[1], seasonal_d=seasonal_d)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        warnings.simplefilter("ignore", ConvergenceWarning)
        if seasonal_order is None:
            model = ARIMA(
                history,
                order=order,
                trend=effective_trend,
                enforce_stationarity=False,
                enforce_invertibility=False,
            )
            return model.fit(method_kwargs={"maxiter": int(maxiter)})

        model = SARIMAX(
            history,
            order=order,
            seasonal_order=seasonal_order,
            trend=effective_trend,
            enforce_stationarity=False,
            enforce_invertibility=False,
        )
        return model.fit(disp=False, maxiter=int(maxiter))


def rolling_walk_forward_forecast(
    history_prefix: np.ndarray,
    eval_anchors: np.ndarray,
    order: tuple[int, int, int],
    seasonal_order: tuple[int, int, int, int] | None = None,
    trend: str = "c",
    refit_every: int = 20,
    maxiter: int = 150,
) -> np.ndarray:
    """Perform strictly causal expanding-window 1-step-ahead walk-forward forecasting.

    For each step ``i`` in ``eval_anchors``, the Kalman state is updated with
    ``eval_anchors[i]`` (representing the observed closing price ``P_t`` on anchor
    date ``t``), and a 1-step-ahead forecast ``P_{t+1}`` is generated. Parameters
    are re-estimated every ``refit_every`` steps; intermediate steps use
    ``res.append([obs], refit=False)`` so zero future observations ever enter.

    Args:
        history_prefix: 1D array of observations strictly preceding ``eval_anchors``.
        eval_anchors: 1D array of observed anchor prices ``P_t`` whose next-day
            values ``P_{t+1}`` are to be forecast.
        order: Non-seasonal ``(p, d, q)`` order.
        seasonal_order: Optional seasonal ``(P, D, Q, s)`` order for SARIMA.
        trend: Trend parameter (``'c'`` or ``'n'``).
        refit_every: Re-fit frequency in trading sessions (``<= 1`` refits every step).
        maxiter: Maximum optimizer iterations per refit.

    Returns:
        1D float64 array of 1-step-ahead forecasts matching ``len(eval_anchors)``.
    """
    prefix = np.asarray(history_prefix, dtype=np.float64).ravel()
    anchors = np.asarray(eval_anchors, dtype=np.float64).ravel()
    if len(prefix) < 20:
        raise ValueError(f"history_prefix must have >= 20 points, got {len(prefix)}.")
    if len(anchors) == 0:
        return np.empty(0, dtype=np.float64)

    preds = np.empty(len(anchors), dtype=np.float64)
    history_buf = list(prefix)
    refit_step = max(1, int(refit_every))

    # Initialize state-space model on prefix + first anchor (strictly causal up to t=0)
    history_buf.append(float(anchors[0]))
    fitted_res = _fit_state_space_model(
        np.asarray(history_buf, dtype=np.float64),
        order=order,
        seasonal_order=seasonal_order,
        trend=trend,
        maxiter=maxiter,
    )
    preds[0] = float(np.asarray(fitted_res.forecast(steps=1), dtype=np.float64)[0])

    for i in range(1, len(anchors)):
        obs = float(anchors[i])
        history_buf.append(obs)
        if i % refit_step == 0:
            fitted_res = _fit_state_space_model(
                np.asarray(history_buf, dtype=np.float64),
                order=order,
                seasonal_order=seasonal_order,
                trend=trend,
                maxiter=maxiter,
            )
        else:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", UserWarning)
                warnings.simplefilter("ignore", ConvergenceWarning)
                fitted_res = fitted_res.append([obs], refit=False)

        preds[i] = float(np.asarray(fitted_res.forecast(steps=1), dtype=np.float64)[0])

    if not np.isfinite(preds).all():
        raise ValueError("Non-finite predictions produced during walk-forward forecasting.")
    return preds


def run_statistical_baselines(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    models_cfg: dict[str, Any],
    price_col: str = "hpg_close",
    target_col: str = "target_next_close",
) -> StatisticalBaselineResult:
    """Train and evaluate Naive Random Walk, ARIMA, and SARIMA on HPG splits.

    Args:
        train_df: Chronological Train DataFrame with raw VND prices.
        val_df: Chronological Validation DataFrame with raw VND prices.
        test_df: Chronological Test DataFrame with raw VND prices.
        models_cfg: Loaded dictionary from ``configs/models_config.yaml``.
        price_col: Anchor closing price column in VND (default ``'hpg_close'``).
        target_col: Next-session target price column in VND (default ``'target_next_close'``).

    Returns:
        :class:`StatisticalBaselineResult` with validation/test metrics and predictions.
    """
    baselines_cfg = models_cfg.get("baselines", {})
    eval_cfg = baselines_cfg.get("evaluation", {})
    stat_cfg = baselines_cfg.get("statistical_params", {})
    threshold = float(eval_cfg.get("direction_threshold", 0.005))

    arima_cfg = stat_cfg.get("arima", {})
    sarima_cfg = stat_cfg.get("sarima", {})

    y_train_close = train_df[price_col].to_numpy(dtype=np.float64)
    y_val_close = val_df[price_col].to_numpy(dtype=np.float64)
    y_test_close = test_df[price_col].to_numpy(dtype=np.float64)

    y_val_true = val_df[target_col].to_numpy(dtype=np.float64)
    y_test_true = test_df[target_col].to_numpy(dtype=np.float64)

    # 1. Select optimal ARIMA & SARIMA orders strictly on Train
    arima_candidates = [tuple(o) for o in arima_cfg.get("candidate_orders", [[1, 1, 1]])]
    best_arima_order, arima_grid_df = select_best_arima_order(
        y_train_close,
        candidate_orders=arima_candidates,
        ic=str(arima_cfg.get("ic", "aic")),
        trend=str(arima_cfg.get("trend", "c")),
        maxiter=int(arima_cfg.get("maxiter", 200)),
    )

    sarima_candidates = [tuple(o) for o in sarima_cfg.get("candidate_orders", [[1, 1, 1]])]
    sarima_s_candidates = [
        tuple(o) for o in sarima_cfg.get("candidate_seasonal_orders", [[1, 0, 1, 5]])
    ]
    best_sarima_order, best_sarima_seasonal, sarima_grid_df = select_best_sarima_order(
        y_train_close,
        candidate_orders=sarima_candidates,
        candidate_seasonal_orders=sarima_s_candidates,
        ic=str(sarima_cfg.get("ic", "aic")),
        trend=str(sarima_cfg.get("trend", "c")),
        maxiter=int(sarima_cfg.get("maxiter", 150)),
    )

    # 2. Walk-forward 1-step-ahead evaluation on Validation and Test
    val_preds: dict[str, np.ndarray] = {}
    test_preds: dict[str, np.ndarray] = {}
    val_rows: list[dict[str, Any]] = []
    test_rows: list[dict[str, Any]] = []

    # Naive Random Walk baseline: P_hat_{t+1} = P_t
    val_preds["Naive_RW"] = y_val_close.copy()
    test_preds["Naive_RW"] = y_test_close.copy()
    val_rows.append(
        {
            "model": "Naive_RW",
            "family": "Statistical",
            "order": "P_t",
            "elapsed_sec": 0.0,
            **evaluate_hpg_forecast(y_val_close, y_val_true, val_preds["Naive_RW"], threshold),
        }
    )
    test_rows.append(
        {
            "model": "Naive_RW",
            "family": "Statistical",
            "order": "P_t",
            "elapsed_sec": 0.0,
            **evaluate_hpg_forecast(y_test_close, y_test_true, test_preds["Naive_RW"], threshold),
        }
    )

    # ARIMA walk-forward
    t0 = time.perf_counter()
    val_preds["ARIMA"] = rolling_walk_forward_forecast(
        history_prefix=y_train_close,
        eval_anchors=y_val_close,
        order=best_arima_order,
        seasonal_order=None,
        trend=str(arima_cfg.get("trend", "c")),
        refit_every=int(arima_cfg.get("refit_every", 20)),
        maxiter=int(arima_cfg.get("maxiter", 200)),
    )
    arima_val_sec = time.perf_counter() - t0

    t0 = time.perf_counter()
    test_preds["ARIMA"] = rolling_walk_forward_forecast(
        history_prefix=np.concatenate([y_train_close, y_val_close]),
        eval_anchors=y_test_close,
        order=best_arima_order,
        seasonal_order=None,
        trend=str(arima_cfg.get("trend", "c")),
        refit_every=int(arima_cfg.get("refit_every", 20)),
        maxiter=int(arima_cfg.get("maxiter", 200)),
    )
    arima_test_sec = time.perf_counter() - t0

    val_rows.append(
        {
            "model": "ARIMA",
            "family": "Statistical",
            "order": f"ARIMA{best_arima_order}",
            "elapsed_sec": float(arima_val_sec),
            **evaluate_hpg_forecast(y_val_close, y_val_true, val_preds["ARIMA"], threshold),
        }
    )
    test_rows.append(
        {
            "model": "ARIMA",
            "family": "Statistical",
            "order": f"ARIMA{best_arima_order}",
            "elapsed_sec": float(arima_test_sec),
            **evaluate_hpg_forecast(y_test_close, y_test_true, test_preds["ARIMA"], threshold),
        }
    )

    # SARIMA walk-forward
    t0 = time.perf_counter()
    val_preds["SARIMA"] = rolling_walk_forward_forecast(
        history_prefix=y_train_close,
        eval_anchors=y_val_close,
        order=best_sarima_order,
        seasonal_order=best_sarima_seasonal,
        trend=str(sarima_cfg.get("trend", "c")),
        refit_every=int(sarima_cfg.get("refit_every", 40)),
        maxiter=int(sarima_cfg.get("maxiter", 150)),
    )
    sarima_val_sec = time.perf_counter() - t0

    t0 = time.perf_counter()
    test_preds["SARIMA"] = rolling_walk_forward_forecast(
        history_prefix=np.concatenate([y_train_close, y_val_close]),
        eval_anchors=y_test_close,
        order=best_sarima_order,
        seasonal_order=best_sarima_seasonal,
        trend=str(sarima_cfg.get("trend", "c")),
        refit_every=int(sarima_cfg.get("refit_every", 40)),
        maxiter=int(sarima_cfg.get("maxiter", 150)),
    )
    sarima_test_sec = time.perf_counter() - t0

    sarima_label = f"SARIMA{best_sarima_order}x{best_sarima_seasonal}"
    val_rows.append(
        {
            "model": "SARIMA",
            "family": "Statistical",
            "order": sarima_label,
            "elapsed_sec": float(sarima_val_sec),
            **evaluate_hpg_forecast(y_val_close, y_val_true, val_preds["SARIMA"], threshold),
        }
    )
    test_rows.append(
        {
            "model": "SARIMA",
            "family": "Statistical",
            "order": sarima_label,
            "elapsed_sec": float(sarima_test_sec),
            **evaluate_hpg_forecast(y_test_close, y_test_true, test_preds["SARIMA"], threshold),
        }
    )

    return StatisticalBaselineResult(
        val_metrics_df=pd.DataFrame(val_rows),
        test_metrics_df=pd.DataFrame(test_rows),
        val_predictions=val_preds,
        test_predictions=test_preds,
        arima_grid_df=arima_grid_df,
        sarima_grid_df=sarima_grid_df,
        best_arima_order=best_arima_order,
        best_sarima_order=best_sarima_order,
        best_sarima_seasonal_order=best_sarima_seasonal,
    )
