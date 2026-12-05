"""Unit tests for Task T3.2 Single Deep Learning Baselines."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from src.features.splitter import inverse_transform_target, load_split_artifacts
from src.models.baselines.dl_single import (
    build_sequence_sliding_windows,
    build_single_dl_model,
    train_single_dl_model,
)
from src.utils.config import load_yaml_config, resolve_project_path


def test_sequence_sliding_windows_shapes_and_zero_future_leakage() -> None:
    splits = load_split_artifacts("data/processed/splits")
    feature_names = list(splits["metadata"]["feature_names"])

    X_train = splits["train_scaled"][feature_names].to_numpy(dtype=np.float32)
    X_val = splits["val_scaled"][feature_names].to_numpy(dtype=np.float32)
    X_test_orig = splits["test_scaled"][feature_names].to_numpy(dtype=np.float32)

    y_train_s = splits["train_scaled"]["target_next_close_scaled"].to_numpy(dtype=np.float32)
    y_val_s = splits["val_scaled"]["target_next_close_scaled"].to_numpy(dtype=np.float32)
    y_test_s = splits["test_scaled"]["target_next_close_scaled"].to_numpy(dtype=np.float32)

    seq_orig = build_sequence_sliding_windows(
        X_train=X_train,
        X_val=X_val,
        X_test=X_test_orig,
        y_train_scaled=y_train_s,
        y_val_scaled=y_val_s,
        y_test_scaled=y_test_s,
        train_df=splits["train_raw"],
        val_df=splits["val_raw"],
        test_df=splits["test_raw"],
        scaler_y=splits["scaler_y"],
        base_feature_names=feature_names,
        window_size=20,
    )

    assert seq_orig.X_train.shape == (len(X_train) - 19, 20, len(feature_names))
    assert seq_orig.X_val.shape == (len(X_val), 20, len(feature_names))
    assert seq_orig.X_test.shape == (len(X_test_orig), 20, len(feature_names))

    cutoff = 25
    X_test_mut = X_test_orig.copy()
    X_test_mut[cutoff + 1 :] = X_test_mut[cutoff + 1 :] * 10.0 + 3.0
    test_raw_mut = splits["test_raw"].copy()
    test_raw_mut.loc[cutoff + 1 :, "hpg_close"] = 99999.0

    seq_mut = build_sequence_sliding_windows(
        X_train=X_train,
        X_val=X_val,
        X_test=X_test_mut,
        y_train_scaled=y_train_s,
        y_val_scaled=y_val_s,
        y_test_scaled=y_test_s,
        train_df=splits["train_raw"],
        val_df=splits["val_raw"],
        test_df=test_raw_mut,
        scaler_y=splits["scaler_y"],
        base_feature_names=feature_names,
        window_size=20,
    )

    assert np.array_equal(seq_orig.X_train, seq_mut.X_train)
    assert np.array_equal(seq_orig.X_val, seq_mut.X_val)
    assert np.array_equal(seq_orig.X_test[: cutoff + 1], seq_mut.X_test[: cutoff + 1])


def test_all_four_dl_architectures_forward_and_training() -> None:
    splits = load_split_artifacts("data/processed/splits")
    models_cfg = load_yaml_config("models_config.yaml")
    dl_cfg = dict(models_cfg["baselines"]["dl_params"])
    dl_cfg["max_epochs"] = 2
    dl_cfg["early_stopping_patience"] = 2

    feature_names = list(splits["metadata"]["feature_names"])
    seq_ds = build_sequence_sliding_windows(
        X_train=splits["train_scaled"][feature_names].to_numpy(dtype=np.float32),
        X_val=splits["val_scaled"][feature_names].to_numpy(dtype=np.float32),
        X_test=splits["test_scaled"][feature_names].to_numpy(dtype=np.float32),
        y_train_scaled=splits["train_scaled"]["target_next_close_scaled"].to_numpy(dtype=np.float32),
        y_val_scaled=splits["val_scaled"]["target_next_close_scaled"].to_numpy(dtype=np.float32),
        y_test_scaled=splits["test_scaled"]["target_next_close_scaled"].to_numpy(dtype=np.float32),
        train_df=splits["train_raw"],
        val_df=splits["val_raw"],
        test_df=splits["test_raw"],
        scaler_y=splits["scaler_y"],
        base_feature_names=feature_names,
        window_size=10,
    )

    sample_x = torch.from_numpy(seq_ds.X_val[:8])
    sample_a = torch.from_numpy(seq_ds.anchor_val_scaled[:8])

    for arch in ("LSTM", "BiLSTM", "GRU", "1D-CNN"):
        net = build_single_dl_model(arch_name=arch, input_dim=len(feature_names), dl_cfg=dl_cfg)
        net.eval()
        with torch.no_grad():
            out = net(sample_x, sample_a)
        assert out.shape == (8, 1)
        assert torch.isfinite(out).all()

        res = train_single_dl_model(
            arch_name=arch,
            seq_ds=seq_ds,
            scaler_y=splits["scaler_y"],
            dl_cfg=dl_cfg,
            seed=42,
            device=torch.device("cpu"),
        )
        assert res.val_pred_vnd.shape == (len(splits["val_raw"]),)
        assert res.test_pred_vnd.shape == (len(splits["test_raw"]),)
        assert np.isfinite(res.test_pred_vnd).all()
        assert (res.test_pred_vnd > 1000.0).all()

        roundtrip = inverse_transform_target(splits["scaler_y"], seq_ds.y_test_scaled)
        assert np.allclose(roundtrip, seq_ds.y_test_raw, atol=1e-2)


def test_persisted_t32_artifacts_integrity() -> None:
    out_dir = resolve_project_path("experiments/baselines")
    expected_files = [
        "dl_single_lookback_validation_grid.csv",
        "dl_single_validation_metrics.csv",
        "dl_single_test_metrics.csv",
        "dl_single_training_history.csv",
        "dl_single_test_predictions.csv",
        "dl_single_test_predictions.parquet",
        "all_baselines_combined_test_metrics.csv",
        "dl_single_summary.json",
        "dl_single_learning_curves.png",
        "dl_single_test_price_forecast.png",
        "dl_single_lookback_sensitivity.png",
        "all_baselines_t31_t32_comparison.png",
    ]
    for fname in expected_files:
        fpath: Path = out_dir / fname
        assert fpath.exists(), f"Missing Task T3.2 artifact: {fpath}"

    test_metrics = pd.read_csv(out_dir / "dl_single_test_metrics.csv")
    assert set(test_metrics["model"]) == {"LSTM", "BiLSTM", "GRU", "1D-CNN"}
    assert test_metrics.isna().sum().sum() == 0

    summary = json.loads((out_dir / "dl_single_summary.json").read_text(encoding="utf-8"))
    assert summary["train_rows"] == 1436
    assert summary["val_rows"] == 308
    assert summary["test_rows"] == 308
