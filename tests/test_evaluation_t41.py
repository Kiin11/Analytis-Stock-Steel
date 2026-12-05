"""Unit tests for Phase 4 Task T4.1 statistical evaluation and DM tests."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from src.evaluation.metrics import build_model_evaluation_table, verify_vnd_price_scale
from src.evaluation.statistical_tests import (
    build_dm_comparison_table,
    diebold_mariano_test,
    pesaran_timmermann_test,
)
from src.utils.config import resolve_project_path


def test_verify_vnd_price_scale_rejects_minmax_scaled() -> None:
    scaled = np.array([0.12, 0.45, 0.89], dtype=float)
    with pytest.raises(ValueError, match="inverse_transform"):
        verify_vnd_price_scale(scaled, label="test_scaled")

    valid_vnd = np.array([19900.0, 20090.0, 20270.0], dtype=float)
    verify_vnd_price_scale(valid_vnd, label="test_vnd")


def test_metrics_and_statistical_tests_synthetic() -> None:
    rng = np.random.default_rng(42)
    curr = np.full(100, 20000.0)
    actual = curr * (1.0 + rng.normal(0.001, 0.015, size=100))
    pred_good = actual + rng.normal(0.0, 120.0, size=100)
    pred_bad = actual + rng.normal(0.0, 600.0, size=100)

    table = build_model_evaluation_table(
        predictions_dict={"Good": pred_good, "Bad": pred_bad},
        current_close_vnd=curr,
        y_true_vnd=actual,
        threshold=0.005,
    )
    assert list(table["model"]) == ["Good", "Bad"]
    assert table.loc[0, "rmse"] < table.loc[1, "rmse"]

    dm = diebold_mariano_test(actual, pred_good, pred_bad, h=1, power=2)
    assert dm["dm_stat"] < 0
    assert dm["significant_05"] is True

    dm_tbl = build_dm_comparison_table(
        y_true_vnd=actual,
        model_predictions={"Good": pred_good, "Bad": pred_bad},
        reference_models=["Good"],
        h=1,
    )
    assert len(dm_tbl) == 2
    assert bool(dm_tbl.loc[dm_tbl["candidate_model"] == "Bad", "significant_05_mse"].iloc[0])

    pt = pesaran_timmermann_test(curr, actual, pred_good, threshold=0.0)
    assert "pt_stat" in pt and 0.0 <= float(pt["p_value"]) <= 1.0


def test_persisted_t41_artifacts_and_dm_significance() -> None:
    eval_dir = resolve_project_path("experiments/evaluation")
    required = [
        eval_dir / "t41_all_models_metrics_vnd.csv",
        eval_dir / "t41_dm_test_vs_proposed.csv",
        eval_dir / "t41_dm_pairwise_matrix_pvalues.csv",
        eval_dir / "t41_evaluation_summary.json",
        eval_dir / "t41_dm_pvalue_heatmap.png",
        eval_dir / "t41_regression_directional_comparison.png",
        eval_dir / "predictions_npy" / "actual_next_close_vnd.npy",
        eval_dir / "predictions_npy" / "pred_proposed_full_vmd.npy",
        eval_dir / "predictions_npy" / "pred_proposed_full_wt.npy",
    ]
    for path in required:
        assert path.exists(), f"Missing T4.1 artifact: {path}"

    df = pd.read_csv(eval_dir / "t41_all_models_metrics_vnd.csv")
    assert len(df) == 18
    assert df["rmse"].min() > 400.0  # VND scale verified

    dm_df = pd.read_csv(eval_dir / "t41_dm_test_vs_proposed.csv")
    vmd_vs_attn = dm_df[
        (dm_df["reference_model"] == "Proposed_Full_VMD")
        & (dm_df["candidate_model"] == "Ablation_wo_Attention")
    ].iloc[0]
    assert vmd_vs_attn["dm_stat_mse"] < 0
    assert vmd_vs_attn["p_value_two_sided_mse"] < 0.05

    for ml_model in ("SVR", "RandomForest", "XGBoost"):
        row = dm_df[
            (dm_df["reference_model"] == "Proposed_Full_VMD")
            & (dm_df["candidate_model"] == ml_model)
        ].iloc[0]
        assert row["dm_stat_mse"] < 0
        assert row["p_value_two_sided_mse"] < 0.05

    summary = json.loads((eval_dir / "t41_evaluation_summary.json").read_text(encoding="utf-8"))
    assert summary["vnd_price_verified"] is True
    assert summary["n_test_samples"] == 308
