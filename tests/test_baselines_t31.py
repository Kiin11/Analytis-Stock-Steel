"""Unit tests for Task T3.1 statistical and classical ML baselines."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.evaluation.metrics import (
    classify_direction_3class,
    compute_regression_metrics,
    evaluate_hpg_forecast,
)
from src.evaluation.statistical_tests import diebold_mariano_test
from src.features.splitter import inverse_transform_target, load_split_artifacts
from src.models.baselines.ml_models import (
    build_ml_baseline_regressors,
    build_tabular_sliding_windows,
)
from src.models.baselines.statistical import (
    rolling_walk_forward_forecast,
    select_best_arima_order,
    select_best_sarima_order,
)
from src.utils.config import load_yaml_config, resolve_project_path


def test_arima_sarima_causal_walk_forward_no_leakage() -> None:
    rng = np.random.default_rng(42)
    series_orig = 15000.0 + np.cumsum(rng.normal(5.0, 120.0, size=120))
    prefix = series_orig[:80]
    anchors_orig = series_orig[80:]

    cutoff = 15
    anchors_mut = anchors_orig.copy()
    anchors_mut[cutoff + 1 :] = anchors_mut[cutoff + 1 :] * 5.0 + 25000.0

    best_arima, grid_arima = select_best_arima_order(
        prefix, candidate_orders=[(1, 1, 0), (1, 1, 1)], ic="aic", trend="t"
    )
    assert not grid_arima.empty

    pred_orig = rolling_walk_forward_forecast(
        prefix, anchors_orig, order=best_arima, trend="t", refit_every=5
    )
    pred_mut = rolling_walk_forward_forecast(
        prefix, anchors_mut, order=best_arima, trend="t", refit_every=5
    )
    assert pred_orig.shape == anchors_orig.shape
    assert np.isfinite(pred_orig).all()
    assert np.allclose(pred_orig[: cutoff + 1], pred_mut[: cutoff + 1], atol=1e-9)

    best_s_ord, best_s_seas, grid_sarima = select_best_sarima_order(
        prefix,
        candidate_orders=[(1, 1, 0)],
        candidate_seasonal_orders=[(1, 0, 0, 5)],
        ic="aic",
        trend="t",
    )
    assert not grid_sarima.empty
    s_pred_orig = rolling_walk_forward_forecast(
        prefix,
        anchors_orig,
        order=best_s_ord,
        seasonal_order=best_s_seas,
        trend="t",
        refit_every=10,
    )
    s_pred_mut = rolling_walk_forward_forecast(
        prefix,
        anchors_mut,
        order=best_s_ord,
        seasonal_order=best_s_seas,
        trend="t",
        refit_every=10,
    )
    assert np.allclose(s_pred_orig[: cutoff + 1], s_pred_mut[: cutoff + 1], atol=1e-9)


def test_tabular_sliding_windows_zero_future_leakage() -> None:
    splits = load_split_artifacts("data/processed/splits")
    feature_names = list(splits["metadata"]["feature_names"])

    X_train = splits["train_scaled"][feature_names].to_numpy(dtype=float)
    X_val = splits["val_scaled"][feature_names].to_numpy(dtype=float)
    X_test_orig = splits["test_scaled"][feature_names].to_numpy(dtype=float)

    y_train_s = splits["train_scaled"]["target_next_close_scaled"].to_numpy(dtype=float)
    y_val_s = splits["val_scaled"]["target_next_close_scaled"].to_numpy(dtype=float)
    y_test_s_orig = splits["test_scaled"]["target_next_close_scaled"].to_numpy(dtype=float)

    tab_orig = build_tabular_sliding_windows(
        X_train=X_train,
        X_val=X_val,
        X_test=X_test_orig,
        y_train_scaled=y_train_s,
        y_val_scaled=y_val_s,
        y_test_scaled=y_test_s_orig,
        train_df=splits["train_raw"],
        val_df=splits["val_raw"],
        test_df=splits["test_raw"],
        base_feature_names=feature_names,
        window_size=20,
    )

    cutoff = 25
    X_test_mut = X_test_orig.copy()
    X_test_mut[cutoff + 1 :] = X_test_mut[cutoff + 1 :] * 10.0 + 3.0
    test_raw_mut = splits["test_raw"].copy()
    test_raw_mut.loc[cutoff + 1 :, "hpg_close"] = 99999.0

    tab_mut = build_tabular_sliding_windows(
        X_train=X_train,
        X_val=X_val,
        X_test=X_test_mut,
        y_train_scaled=y_train_s,
        y_val_scaled=y_val_s,
        y_test_scaled=y_test_s_orig,
        train_df=splits["train_raw"],
        val_df=splits["val_raw"],
        test_df=test_raw_mut,
        base_feature_names=feature_names,
        window_size=20,
    )

    assert np.array_equal(tab_orig.X_train, tab_mut.X_train)
    assert np.array_equal(tab_orig.X_val, tab_mut.X_val)
    assert np.array_equal(tab_orig.X_test[: cutoff + 1], tab_mut.X_test[: cutoff + 1])
    assert len(tab_orig.X_val) == len(splits["val_raw"])
    assert len(tab_orig.X_test) == len(splits["test_raw"])


def test_metrics_and_diebold_mariano_sanity() -> None:
    curr = np.array([20000.0, 20000.0, 20000.0, 20000.0, 20000.0, 20000.0])
    y_true = np.array([20300.0, 19700.0, 20020.0, 20400.0, 19600.0, 20000.0])
    y_good = np.array([20280.0, 19720.0, 20010.0, 20390.0, 19610.0, 20010.0])
    y_bad = np.array([19500.0, 20600.0, 20800.0, 19300.0, 20900.0, 21000.0])

    classes = classify_direction_3class(curr, y_true, threshold=0.005)
    assert list(classes) == [1, -1, 0, 1, -1, 0]

    reg = compute_regression_metrics(y_true, y_good)
    assert reg["rmse"] < 25.0
    assert reg["r2"] > 0.99

    ev = evaluate_hpg_forecast(curr, y_true, y_good, threshold=0.005)
    assert ev["da_3class"] == 1.0
    assert ev["f1_macro"] == 1.0
    assert ev["mcc"] == 1.0

    dm = diebold_mariano_test(y_true, y_good, y_bad, h=1, power=2)
    assert dm["dm_stat"] < 0.0
    assert dm["p_value_two_sided"] < 0.05
    assert dm["significant_05"] is True


def test_ml_models_inverse_transform_range() -> None:
    splits = load_split_artifacts("data/processed/splits")
    models_cfg = load_yaml_config("models_config.yaml")
    ml_cfg = models_cfg["baselines"]["ml_params"]
    feature_names = list(splits["metadata"]["feature_names"])

    tab_ds = build_tabular_sliding_windows(
        X_train=splits["train_scaled"][feature_names].to_numpy(dtype=float),
        X_val=splits["val_scaled"][feature_names].to_numpy(dtype=float),
        X_test=splits["test_scaled"][feature_names].to_numpy(dtype=float),
        y_train_scaled=splits["train_scaled"]["target_next_close_scaled"].to_numpy(dtype=float),
        y_val_scaled=splits["val_scaled"]["target_next_close_scaled"].to_numpy(dtype=float),
        y_test_scaled=splits["test_scaled"]["target_next_close_scaled"].to_numpy(dtype=float),
        train_df=splits["train_raw"],
        val_df=splits["val_raw"],
        test_df=splits["test_raw"],
        base_feature_names=feature_names,
        window_size=10,
    )
    models, _ = build_ml_baseline_regressors(ml_cfg, seed=42)
    scaler_y = splits["scaler_y"]

    for name, est in models.items():
        est.fit(tab_ds.X_train, tab_ds.y_train_scaled)
        pred_s = est.predict(tab_ds.X_val)
        pred_vnd = inverse_transform_target(scaler_y, pred_s)
        assert np.isfinite(pred_vnd).all(), f"{name} produced non-finite predictions"
        assert (pred_vnd > 1000.0).all(), f"{name} produced implausible VND prices"


def test_persisted_t31_artifacts_integrity() -> None:
    out_dir = resolve_project_path("experiments/baselines")
    expected_files = [
        "arima_order_grid.csv",
        "sarima_order_grid.csv",
        "ml_lookback_validation_grid.csv",
        "baseline_validation_metrics.csv",
        "baseline_test_metrics.csv",
        "baseline_feature_importance.csv",
        "baseline_test_predictions.csv",
        "baseline_test_predictions.parquet",
        "baseline_summary.json",
        "baseline_test_price_forecast.png",
        "baseline_error_comparison.png",
        "ml_lookback_sensitivity.png",
        "baseline_feature_importance_top15.png",
    ]
    for fname in expected_files:
        fpath: Path = out_dir / fname
        assert fpath.exists(), f"Missing Task T3.1 artifact: {fpath}"

    test_metrics = pd.read_csv(out_dir / "baseline_test_metrics.csv")
    assert set(test_metrics["model"]) == {
        "Naive_RW",
        "ARIMA",
        "SARIMA",
        "SVR",
        "RandomForest",
        "XGBoost",
    }
    assert test_metrics.isna().sum().sum() == 0

    summary = json.loads((out_dir / "baseline_summary.json").read_text(encoding="utf-8"))
    assert summary["train_rows"] == 1436
    assert summary["val_rows"] == 308
    assert summary["test_rows"] == 308
