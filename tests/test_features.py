"""Unit tests for HPG 15 technical indicators, adjusted OHLC validation, and stationarity."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.features.stationarity import (
    compute_acf_pacf_values,
    compute_descriptive_stats,
    plot_acf_pacf_panel,
    run_adf_suite,
)
from src.features.technical_indicators import (
    HPG_LOG_RETURN_SOURCE_MAP,
    HPG_TECHNICAL_INDICATOR_COLS,
    build_hpg_feature_matrix,
    get_hpg_model_feature_columns,
    validate_adjusted_ohlc,
)
from src.utils.config import resolve_project_path


def test_hpg_15_technical_indicators_and_zero_nan() -> None:
    master_path = resolve_project_path("data/processed/master_dataset.parquet")
    master_df = pd.read_parquet(master_path)
    features_df = build_hpg_feature_matrix(master_df)

    # Warm-up (first 59 rows for SMA_60) dropped, zero NaN/Inf remaining
    assert len(features_df) == len(master_df) - 59
    assert features_df.isna().sum().sum() == 0
    numeric_arr = features_df.select_dtypes(include=[np.number]).to_numpy(dtype=float)
    assert np.isfinite(numeric_arr).all()

    for col in HPG_TECHNICAL_INDICATOR_COLS:
        assert col in features_df.columns, f"Missing indicator column: {col}"
    for ret_col in HPG_LOG_RETURN_SOURCE_MAP.values():
        assert ret_col in features_df.columns, f"Missing log-return column: {ret_col}"

    assert (features_df["rsi_14"] >= 0.0).all() and (features_df["rsi_14"] <= 100.0).all()
    assert (features_df["stoch_k_14"] >= 0.0).all() and (features_df["stoch_k_14"] <= 100.0).all()
    assert (features_df["stoch_d_3"] >= 0.0).all() and (features_df["stoch_d_3"] <= 100.0).all()
    assert (features_df["bb_upper_20"] >= features_df["bb_middle_20"]).all()
    assert (features_df["bb_middle_20"] >= features_df["bb_lower_20"]).all()
    assert (features_df["atr_14"] > 0.0).all()
    assert (features_df["hpg_close"] > 0.0).all()
    assert (features_df["hpg_volume"] >= 0.0).all()

    model_cols = get_hpg_model_feature_columns(features_df)
    assert "trade_date" not in model_cols
    assert "hpg_raw_close" not in model_cols
    assert "is_complete_row" not in model_cols
    assert len(model_cols) >= 35


def test_validate_adjusted_ohlc_catches_invalid_data() -> None:
    master_path = resolve_project_path("data/processed/master_dataset.parquet")
    master_df = pd.read_parquet(master_path)

    bad_hl = master_df.copy()
    bad_hl.loc[10, "hpg_high"] = bad_hl.loc[10, "hpg_low"] - 10.0
    with pytest.raises(ValueError, match="hpg_high < hpg_low"):
        validate_adjusted_ohlc(bad_hl)

    bad_close = master_df.copy()
    bad_close.loc[5, "hpg_close"] = 0.0
    with pytest.raises(ValueError, match="non-positive"):
        validate_adjusted_ohlc(bad_close)


def test_stationarity_stats_adf_and_plots(tmp_path: Path) -> None:
    master_path = resolve_project_path("data/processed/master_dataset.parquet")
    master_df = pd.read_parquet(master_path)
    features_df = build_hpg_feature_matrix(master_df)

    desc_df = compute_descriptive_stats(
        features_df, columns=["hpg_close", "hpg_log_return", "rsi_14"]
    )
    assert len(desc_df) == 3
    assert {"mean", "std", "skewness", "kurtosis", "jarque_bera_pvalue"}.issubset(
        desc_df.columns
    )

    adf_df = run_adf_suite(
        features_df, columns=["hpg_close", "hpg_close_diff1", "hpg_log_return"]
    )
    adf_map = adf_df.set_index("variable")
    assert not bool(adf_map.loc["hpg_close", "is_stationary"])
    assert bool(adf_map.loc["hpg_close_diff1", "is_stationary"])
    assert bool(adf_map.loc["hpg_log_return", "is_stationary"])
    assert float(adf_map.loc["hpg_log_return", "p_value"]) < 0.05

    acf_df = compute_acf_pacf_values(features_df["hpg_log_return"], nlags=20)
    assert len(acf_df) == 21
    assert np.isclose(acf_df.loc[0, "acf"], 1.0)

    plot_out = plot_acf_pacf_panel(
        features_df,
        nlags=20,
        save_path=tmp_path / "acf_pacf_test.png",
        dpi=100,
    )
    assert plot_out.exists()
    assert plot_out.stat().st_size > 1024


def test_persisted_phase2_artifacts_integrity() -> None:
    features_path = resolve_project_path("data/processed/features.parquet")
    scaler_x_path = resolve_project_path("data/processed/splits/scaler_X.joblib")
    scaler_y_path = resolve_project_path("data/processed/splits/scaler_y.joblib")
    bench_path = resolve_project_path("experiments/decomposition/decomposition_benchmark.csv")

    assert features_path.exists()
    assert scaler_x_path.exists()
    assert scaler_y_path.exists()
    assert bench_path.exists()

    feat_df = pd.read_parquet(features_path)
    assert feat_df.isna().sum().sum() == 0
    num_vals = feat_df.select_dtypes(include=[np.number]).to_numpy(dtype=float)
    assert np.isfinite(num_vals).all()

    bench_df = pd.read_csv(bench_path)
    assert len(bench_df) == 6
    assert set(bench_df["method"]) == {"WT", "VMD"}
    assert set(bench_df["window_size"]) == {10, 20, 60}
    assert bench_df.isna().sum().sum() == 0
