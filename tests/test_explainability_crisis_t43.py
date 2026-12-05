"""Unit tests for Task T4.3 Steel Cycle Crisis Analysis and SHAP/Attention XAI."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd

from src.evaluation.explainability import compute_dual_branch_shap_values, load_proposed_checkpoint
from src.features.splitter import load_split_artifacts
from src.models.proposed.dual_branch_net import build_dual_branch_dataset
from src.utils.config import resolve_project_path


def test_persisted_t43_crisis_zero_leakage_and_drawdown_protection() -> None:
    xai_dir = resolve_project_path("experiments/explainability")
    required = [
        xai_dir / "t43_crisis_2021_2022_metrics.csv",
        xai_dir / "t43_crisis_subperiods_comparison.csv",
        xai_dir / "t43_crisis_2021_2022_predictions.parquet",
        xai_dir / "t43_shap_feature_importance.csv",
        xai_dir / "t43_shap_key_drivers.csv",
        xai_dir / "t43_attention_regime_comparison.csv",
        xai_dir / "t43_crisis_xai_summary.json",
        xai_dir / "t43_economic_interpretation_report.md",
        xai_dir / "t43_crisis_2021_2022_equity_drawdown.png",
        xai_dir / "t43_shap_global_importance.png",
        xai_dir / "t43_attention_regime_heatmap.png",
    ]
    for path in required:
        assert path.exists(), f"Missing T4.3 artifact: {path}"

    summary = json.loads((xai_dir / "t43_crisis_xai_summary.json").read_text(encoding="utf-8"))
    assert summary["zero_leakage_pre_crisis_train_end"] < "2021-09-01"
    assert summary["zero_leakage_pre_crisis_val_end"] < "2021-09-01"

    sub_df = pd.read_csv(xai_dir / "t43_crisis_subperiods_comparison.csv").set_index("period")
    crash = sub_df.loc["steel_crash_2022"]
    # Strategy avoids the severe >50% drawdown of passive Buy & Hold in the 2022 crash
    assert crash["max_drawdown_pct"] > crash["buyhold_mdd_pct"]

    attn_df = pd.read_csv(xai_dir / "t43_attention_regime_comparison.csv")
    lag_cols = [c for c in attn_df.columns if c.startswith("attn_")]
    assert len(lag_cols) == 10
    assert np.allclose(attn_df[lag_cols].sum(axis=1), 1.0, atol=1e-4)
    assert np.allclose(
        attn_df["spatial_gate_weight"] + attn_df["temporal_gate_weight"], 1.0, atol=1e-4
    )


def test_shap_explainability_key_drivers_and_finiteness() -> None:
    xai_dir = resolve_project_path("experiments/explainability")
    shap_df = pd.read_csv(xai_dir / "t43_shap_feature_importance.csv")
    assert len(shap_df) == 50  # 42 spatial features + 8 VMD temporal channels (4 modes + 4 velocity)
    assert np.isfinite(shap_df["mean_abs_shap"]).all()
    assert np.isclose(shap_df["importance_pct"].sum(), 100.0, atol=1e-3)

    for key_feat in ("hrc_steel_price", "iron_ore_price", "rsi_14", "hsg_close", "nkg_close"):
        assert key_feat in set(shap_df["feature"])

    # Live sanity check of SHAP wrapper with small subset
    splits = load_split_artifacts("data/processed/splits")
    ds = build_dual_branch_dataset(
        split_artifacts=splits,
        window_size=10,
        decomp_method="vmd",
        use_decomp=True,
        include_velocity=True,
    )
    model = load_proposed_checkpoint(
        "experiments/proposed/saved_models/proposed_full_vmd_L10.pt",
        spatial_dim=ds.X_spatial_train.shape[2],
        temporal_dim=ds.X_temporal_train.shape[2],
    )
    res = compute_dual_branch_shap_values(
        model=model, dual_ds=ds, n_background=12, n_explain=8, explain_residual=True, seed=42
    )
    assert res.shap_values_3d.shape == (8, 10, 50)
    assert np.isfinite(res.shap_values_3d).all()
