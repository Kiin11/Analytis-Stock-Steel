"""Baseline models package (Statistical, Classical ML, and Single Deep Learning)."""

from __future__ import annotations

from typing import Any

from src.models.baselines.ml_models import (
    MLBaselineResult,
    build_ml_baseline_regressors,
    build_tabular_sliding_windows,
    run_ml_baselines,
)
from src.models.baselines.statistical import (
    StatisticalBaselineResult,
    rolling_walk_forward_forecast,
    run_statistical_baselines,
    select_best_arima_order,
    select_best_sarima_order,
)

_DL_EXPORTS = {
    "DLBaselineResult",
    "build_sequence_sliding_windows",
    "build_single_dl_model",
    "run_dl_single_baselines",
    "train_single_dl_model",
}


def __getattr__(name: str) -> Any:
    """Lazily import PyTorch DL baseline symbols so statistical/ML runs do not require torch."""
    if name in _DL_EXPORTS:
        from src.models.baselines import dl_single

        return getattr(dl_single, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "DLBaselineResult",
    "MLBaselineResult",
    "StatisticalBaselineResult",
    "build_ml_baseline_regressors",
    "build_sequence_sliding_windows",
    "build_single_dl_model",
    "build_tabular_sliding_windows",
    "rolling_walk_forward_forecast",
    "run_dl_single_baselines",
    "run_ml_baselines",
    "run_statistical_baselines",
    "select_best_arima_order",
    "select_best_sarima_order",
    "train_single_dl_model",
]
