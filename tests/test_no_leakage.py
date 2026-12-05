"""Unit tests verifying zero look-ahead bias, temporal split ordering, and scaler isolation."""

from __future__ import annotations

import ast
from pathlib import Path

import numpy as np
import pandas as pd

from src.features.decomposition import (
    build_sliding_window_decomposition,
    decompose_window_vmd,
    decompose_window_wt,
    load_decomposed_cache,
    save_decomposed_cache,
)
from src.features.splitter import (
    inverse_transform_target,
    load_split_artifacts,
    save_split_artifacts,
    temporal_train_val_test_split,
)
from src.features.technical_indicators import (
    HPG_LOG_RETURN_SOURCE_MAP,
    HPG_TECHNICAL_INDICATOR_COLS,
    build_hpg_feature_matrix,
)
from src.utils.config import resolve_project_path


def _load_clean_hpg_features() -> pd.DataFrame:
    master_path = resolve_project_path("data/processed/master_dataset.parquet")
    master_df = pd.read_parquet(master_path)
    return build_hpg_feature_matrix(master_df)


def test_temporal_split_strict_date_ordering() -> None:
    features_df = _load_clean_hpg_features()
    bundle = temporal_train_val_test_split(
        features_df,
        train_ratio=0.70,
        val_ratio=0.15,
        test_ratio=0.15,
        scaler_type="minmax",
        feature_range=(0.0, 1.0),
    )

    assert bundle.train_df["trade_date"].max() < bundle.val_df["trade_date"].min()
    assert bundle.val_df["trade_date"].max() < bundle.test_df["trade_date"].min()
    assert bundle.train_df["trade_date"].is_monotonic_increasing
    assert bundle.val_df["trade_date"].is_monotonic_increasing
    assert bundle.test_df["trade_date"].is_monotonic_increasing

    total = len(bundle.train_df) + len(bundle.val_df) + len(bundle.test_df)
    assert total == len(features_df) - 1
    assert abs(len(bundle.train_df) / total - 0.70) < 0.01
    assert abs(len(bundle.val_df) / total - 0.15) < 0.01
    assert abs(len(bundle.test_df) / total - 0.15) < 0.01
    assert bundle.test_df["trade_date"].min().year >= 2024


def test_scaler_zero_test_leakage() -> None:
    features_df = _load_clean_hpg_features()
    orig_bundle = temporal_train_val_test_split(features_df)

    # Mutate all rows in the Test window drastically
    mutated_df = features_df.copy()
    test_start_date = orig_bundle.test_df["trade_date"].min()
    test_mask = mutated_df["trade_date"] >= test_start_date
    for col in orig_bundle.feature_names:
        mutated_df.loc[test_mask, col] = mutated_df.loc[test_mask, col] * 100.0 + 5000.0

    mut_bundle = temporal_train_val_test_split(mutated_df)

    assert np.allclose(orig_bundle.X_train, mut_bundle.X_train)
    assert np.allclose(orig_bundle.X_val, mut_bundle.X_val)
    assert np.allclose(orig_bundle.y_train_scaled, mut_bundle.y_train_scaled)
    assert np.allclose(orig_bundle.scaler_X.data_min_, mut_bundle.scaler_X.data_min_)
    assert np.allclose(orig_bundle.scaler_X.data_max_, mut_bundle.scaler_X.data_max_)
    assert np.allclose(orig_bundle.scaler_y.data_min_, mut_bundle.scaler_y.data_min_)
    assert np.allclose(orig_bundle.scaler_y.data_max_, mut_bundle.scaler_y.data_max_)

    # Train features must lie strictly within [0, 1] (with floating-point tolerance)
    assert orig_bundle.X_train.min() >= -1e-9
    assert orig_bundle.X_train.max() <= 1.0 + 1e-9


def test_technical_indicators_causal_no_lookahead() -> None:
    master_path = resolve_project_path("data/processed/master_dataset.parquet")
    master_orig = pd.read_parquet(master_path)

    cutoff_idx = 1500
    cutoff_date = pd.to_datetime(master_orig.loc[cutoff_idx, "trade_date"])

    master_mut = master_orig.copy()
    future_mask = pd.to_datetime(master_mut["trade_date"]) > cutoff_date
    for col in ("hpg_open", "hpg_high", "hpg_low", "hpg_close", "hsg_close", "iron_ore_price"):
        master_mut.loc[future_mask, col] = master_mut.loc[future_mask, col] * 5.0 + 1000.0
    master_mut.loc[future_mask, "hpg_volume"] = master_mut.loc[future_mask, "hpg_volume"] * 3

    feat_orig = build_hpg_feature_matrix(master_orig)
    feat_mut = build_hpg_feature_matrix(master_mut)

    orig_pre = feat_orig[feat_orig["trade_date"] <= cutoff_date]
    mut_pre = feat_mut[feat_mut["trade_date"] <= cutoff_date]
    assert len(orig_pre) == len(mut_pre) > 0

    check_cols = list(HPG_TECHNICAL_INDICATOR_COLS) + list(HPG_LOG_RETURN_SOURCE_MAP.values())
    for col in check_cols:
        assert np.allclose(orig_pre[col].to_numpy(), mut_pre[col].to_numpy(), atol=1e-12), (
            f"Future mutation leaked into past values of {col}"
        )


def test_scaler_y_inverse_transform_roundtrip(tmp_path) -> None:
    features_df = _load_clean_hpg_features()
    bundle = temporal_train_val_test_split(features_df)

    save_split_artifacts(bundle, output_dir=tmp_path)
    loaded = load_split_artifacts(output_dir=tmp_path)

    recovered_test_vnd = inverse_transform_target(loaded["scaler_y"], bundle.y_test_scaled)
    assert np.allclose(recovered_test_vnd, bundle.y_test_raw, atol=1e-6)


def test_no_bfill_in_etl_or_feature_sources() -> None:
    for rel_dir in ("src/etl", "src/features"):
        dir_path = resolve_project_path(rel_dir)
        for py_file in dir_path.glob("*.py"):
            tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
            for node in ast.walk(tree):
                if isinstance(node, ast.Attribute) and node.attr in {"bfill", "backfill"}:
                    raise AssertionError(
                        f"Prohibited .{node.attr} usage in {py_file}:{node.lineno}"
                    )
                if (
                    isinstance(node, ast.keyword)
                    and node.arg == "method"
                    and isinstance(node.value, ast.Constant)
                    and node.value.value in {"bfill", "backfill"}
                ):
                    raise AssertionError(
                        f"Prohibited method='{node.value.value}' in {py_file}:{node.lineno}"
                    )


def test_sliding_wt_zero_test_leakage() -> None:
    features_df = _load_clean_hpg_features()
    bundle = temporal_train_val_test_split(features_df)

    series_orig = np.concatenate(
        [
            bundle.train_df["hpg_close"].to_numpy(dtype=float),
            bundle.val_df["hpg_close"].to_numpy(dtype=float),
            bundle.test_df["hpg_close"].to_numpy(dtype=float),
        ]
    )
    train_end = len(bundle.train_df)
    val_end = train_end + len(bundle.val_df)

    series_mut = series_orig.copy()
    series_mut[val_end:] = series_mut[val_end:] * 50.0 + 100.0

    wt_params = {"wavelet": "db4", "level": 2, "mode": "symmetric"}
    ds_orig, _ = build_sliding_window_decomposition(
        series_orig, train_end=train_end, val_end=val_end, window_size=20,
        method="wt", method_params=wt_params,
    )
    ds_mut, _ = build_sliding_window_decomposition(
        series_mut, train_end=train_end, val_end=val_end, window_size=20,
        method="wt", method_params=wt_params,
    )

    assert np.array_equal(ds_orig.X_train, ds_mut.X_train)
    assert np.array_equal(ds_orig.X_val, ds_mut.X_val)
    assert np.isfinite(ds_orig.X_train).all()
    assert np.isfinite(ds_orig.X_val).all()
    assert np.isfinite(ds_orig.X_test).all()

    sample_win = series_orig[100:120]
    modes = decompose_window_wt(sample_win, wavelet="db4", level=2, mode="symmetric")
    assert modes.shape == (20, 3)
    assert np.allclose(modes.sum(axis=-1), sample_win, atol=1e-5)


def test_sliding_vmd_zero_test_leakage() -> None:
    features_df = _load_clean_hpg_features()
    bundle = temporal_train_val_test_split(features_df)
    scaled_train = bundle.X_train[:, bundle.feature_names.index("hpg_close")]
    series_orig = scaled_train[:120].astype(float)

    train_end, val_end = 84, 102
    series_mut = series_orig.copy()
    series_mut[val_end:] = series_mut[val_end:] * 50.0 + 100.0

    vmd_params = {"k_modes": 4, "alpha": 2000, "tau": 0.0, "dc": 0, "init": 1, "tol": 1e-7}
    ds_orig, _ = build_sliding_window_decomposition(
        series_orig, train_end=train_end, val_end=val_end, window_size=20,
        method="vmd", method_params=vmd_params,
    )
    ds_mut, _ = build_sliding_window_decomposition(
        series_mut, train_end=train_end, val_end=val_end, window_size=20,
        method="vmd", method_params=vmd_params,
    )

    assert np.allclose(ds_orig.X_train, ds_mut.X_train, atol=1e-10)
    assert np.allclose(ds_orig.X_val, ds_mut.X_val, atol=1e-10)
    assert np.isfinite(ds_orig.X_train).all()
    assert np.isfinite(ds_orig.X_val).all()
    assert np.isfinite(ds_orig.X_test).all()

    modes = decompose_window_vmd(series_orig[20:40], **vmd_params)
    assert modes.shape == (20, 4)
    assert np.sqrt(np.mean((series_orig[20:40] - modes.sum(axis=-1)) ** 2)) < 0.05


def test_sliding_decomposition_future_point_isolation() -> None:
    rng = np.random.default_rng(42)
    series_orig = np.cumsum(rng.normal(0.0, 0.02, size=80)) + 1.0
    t0 = 59  # last anchor in Val before index 60
    series_mut = series_orig.copy()
    series_mut[t0 + 1] += 25.0

    wt_params = {"wavelet": "db4", "level": 2, "mode": "symmetric"}
    vmd_params = {"k_modes": 4, "alpha": 2000, "tau": 0.0, "dc": 0, "init": 1, "tol": 1e-7}

    for method, params in (("wt", wt_params), ("vmd", vmd_params)):
        ds_orig, _ = build_sliding_window_decomposition(
            series_orig, train_end=45, val_end=t0 + 1, window_size=20,
            method=method, method_params=params,
        )
        ds_mut, _ = build_sliding_window_decomposition(
            series_mut, train_end=45, val_end=t0 + 1, window_size=20,
            method=method, method_params=params,
        )
        assert np.array_equal(ds_orig.X_train, ds_mut.X_train)
        assert np.array_equal(ds_orig.X_val, ds_mut.X_val)


def test_decomposition_cache_roundtrip_and_shapes(tmp_path: Path) -> None:
    rng = np.random.default_rng(7)
    series = np.linspace(0.1, 1.0, 140) + rng.normal(0.0, 0.01, size=140)
    train_end, val_end = 100, 120

    for win_len in (10, 20, 60):
        ds, _ = build_sliding_window_decomposition(
            series,
            train_end=train_end,
            val_end=val_end,
            window_size=win_len,
            method="wt",
            method_params={"wavelet": "db4", "level": 2, "mode": "symmetric"},
        )
        assert ds.X_train.shape == (train_end - win_len + 1, win_len, 3)
        assert ds.X_val.shape == (val_end - train_end, win_len, 3)
        assert ds.X_test.shape == (len(series) - val_end, win_len, 3)

        npz_path = save_decomposed_cache(ds, cache_dir=tmp_path)
        loaded = load_decomposed_cache(npz_path)
        assert np.array_equal(ds.X_train, loaded.X_train)
        assert np.array_equal(ds.X_val, loaded.X_val)
        assert np.array_equal(ds.X_test, loaded.X_test)
        assert loaded.config_hash == ds.config_hash
