"""Baseline models package (Statistical, Classical ML, and Single Deep Learning)."""

from src.models.baselines.dl_single import (
    DLBaselineResult,
    build_sequence_sliding_windows,
    build_single_dl_model,
    run_dl_single_baselines,
    train_single_dl_model,
)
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
