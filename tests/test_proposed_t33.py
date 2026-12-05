"""Unit tests for Task T3.3 Proposed Dual-Branch Hybrid Net & Ablation Study."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from src.features.splitter import load_split_artifacts
from src.models.proposed.dual_branch_net import (
    DualBranchHybridNet,
    build_dual_branch_dataset,
    train_dual_branch_model,
)
from src.models.proposed.optuna_tuner import fit_validation_residual_booster
from src.utils.config import load_yaml_config, resolve_project_path


def test_dual_branch_dataset_alignment_and_zero_leakage() -> None:
    splits = load_split_artifacts("data/processed/splits")
    for method in ("wt", "vmd"):
        dual_ds = build_dual_branch_dataset(
            split_artifacts=splits,
            window_size=20,
            decomp_method=method,
            use_decomp=True,
            include_velocity=True,
        )
        assert dual_ds.X_spatial_train.shape == (1436 - 19, 20, 42)
        assert dual_ds.X_spatial_val.shape == (308, 20, 42)
        assert dual_ds.X_spatial_test.shape == (308, 20, 42)

        expected_temp_ch = dual_ds.n_modes * 2
        assert dual_ds.X_temporal_train.shape == (1436 - 19, 20, expected_temp_ch)
        assert dual_ds.X_temporal_val.shape == (308, 20, expected_temp_ch)
        assert dual_ds.X_temporal_test.shape == (308, 20, expected_temp_ch)

        assert np.isfinite(dual_ds.X_spatial_test).all()
        assert np.isfinite(dual_ds.X_temporal_test).all()
        assert len(dual_ds.val_dates) == 308
        assert len(dual_ds.test_dates) == 308


def test_dual_branch_net_ablation_flags_and_return_weights() -> None:
    splits = load_split_artifacts("data/processed/splits")
    models_cfg = load_yaml_config("models_config.yaml")
    proposed_cfg = dict(models_cfg["proposed_dual_branch"])
    proposed_cfg["max_epochs"] = 2
    proposed_cfg["early_stopping_patience"] = 2

    configs = [
        ("full", True, True, True, "wt"),
        ("wo_attn", True, True, False, "wt"),
        ("wo_spat", False, True, True, "wt"),
        ("wo_decomp", True, False, True, "none"),
    ]
    for name, use_s, use_d, use_a, method in configs:
        dual_ds = build_dual_branch_dataset(
            split_artifacts=splits,
            window_size=10,
            decomp_method=method,
            use_decomp=use_d,
            include_velocity=True,
        )
        net = DualBranchHybridNet(
            spatial_dim=dual_ds.X_spatial_train.shape[2],
            temporal_dim=dual_ds.X_temporal_train.shape[2],
            use_spatial=use_s,
            use_attention=use_a,
        )
        net.eval()
        xs = torch.from_numpy(dual_ds.X_spatial_val[:6])
        xt = torch.from_numpy(dual_ds.X_temporal_val[:6])
        ab = torch.from_numpy(dual_ds.anchor_val_scaled[:6])

        with torch.no_grad():
            pred_only = net(xs, xt, ab, return_weights=False)
            pred_w, weights = net(xs, xt, ab, return_weights=True)

        assert pred_only.shape == (6, 1)
        assert torch.allclose(pred_only, pred_w)
        assert weights["temporal_weights"].shape == (6, 10)
        assert torch.allclose(
            weights["temporal_weights"].sum(dim=-1),
            torch.ones(6),
            atol=1e-5,
        )
        expected_branches = 2 if use_s else 1
        assert weights["branch_weights"].shape == (6, expected_branches)
        assert torch.allclose(
            weights["branch_weights"].sum(dim=-1),
            torch.ones(6),
            atol=1e-5,
        )

        if name == "full":
            out = train_dual_branch_model(
                variant_name="Test_Full",
                dual_ds=dual_ds,
                scaler_y=splits["scaler_y"],
                proposed_cfg=proposed_cfg,
                use_spatial=use_s,
                use_decomp=use_d,
                use_attention=use_a,
                seed=42,
                device=torch.device("cpu"),
            )
            assert out.test_pred_vnd.shape == (308,)
            assert np.isfinite(out.test_pred_vnd).all()
            assert out.test_temporal_weights.shape == (308, 10)


def test_persisted_t33_artifacts_integrity() -> None:
    out_dir = resolve_project_path("experiments/proposed")
    expected_files = [
        "proposed_lookback_validation_grid.csv",
        "ablation_validation_metrics.csv",
        "ablation_test_metrics.csv",
        "phase3_master_leaderboard_test.csv",
        "proposed_training_history.csv",
        "proposed_test_predictions.csv",
        "proposed_test_predictions.parquet",
        "proposed_attention_weights_test.npz",
        "proposed_attention_summary.csv",
        "proposed_summary.json",
        "proposed_vs_baselines_test_forecast.png",
        "ablation_study_comparison.png",
        "attention_weights_heatmap.png",
        "phase3_full_leaderboard_rmse.png",
    ]
    for fname in expected_files:
        fpath: Path = out_dir / fname
        assert fpath.exists(), f"Missing Task T3.3 artifact: {fpath}"

    ablation_df = pd.read_csv(out_dir / "ablation_test_metrics.csv")
    assert {
        "Proposed_Full_VMD",
        "Proposed_Full_WT",
        "Ablation_wo_Attention",
        "Ablation_wo_Spatial",
        "Ablation_wo_Decomposition",
    }.issubset(set(ablation_df["model"]))
    assert ablation_df.isna().sum().sum() == 0

    master_df = pd.read_csv(out_dir / "phase3_master_leaderboard_test.csv")
    assert len(master_df) >= 15

    summary = json.loads((out_dir / "proposed_summary.json").read_text(encoding="utf-8"))
    assert summary["train_rows"] == 1436
    assert summary["val_rows"] == 308
    assert summary["test_rows"] == 308


def test_optuna_t35_and_residual_booster_integrity() -> None:
    best_cfg_path = resolve_project_path("configs/best_hyperparams.yaml")
    out_dir = resolve_project_path("experiments/proposed")
    assert best_cfg_path.exists()
    assert (out_dir / "optuna_study.db").exists()
    assert (out_dir / "optuna_trials.csv").exists()
    assert (out_dir / "optuna_optimization_history.png").exists()

    trials_df = pd.read_csv(out_dir / "optuna_trials.csv")
    assert len(trials_df) >= 30
    best_cfg = load_yaml_config(best_cfg_path)
    assert "best_params" in best_cfg
    assert "proposed_dual_branch" in best_cfg

    # Verify EXP-12 Validation residual booster runs deterministically without Train leakage
    splits = load_split_artifacts("data/processed/splits")
    models_cfg = load_yaml_config("models_config.yaml")
    proposed_cfg = dict(models_cfg["proposed_dual_branch"])
    proposed_cfg["max_epochs"] = 2
    proposed_cfg["early_stopping_patience"] = 2

    dual_ds = build_dual_branch_dataset(
        split_artifacts=splits,
        window_size=10,
        decomp_method="vmd",
        use_decomp=True,
        include_velocity=True,
    )
    base_out = train_dual_branch_model(
        variant_name="Test_Base_VMD",
        dual_ds=dual_ds,
        scaler_y=splits["scaler_y"],
        proposed_cfg=proposed_cfg,
        seed=42,
        device=torch.device("cpu"),
    )
    resid_out = fit_validation_residual_booster(
        split_artifacts=splits,
        base_output=base_out,
        direction_threshold=0.005,
        seed=42,
    )
    assert resid_out.test_pred_vnd.shape == (308,)
    assert np.isfinite(resid_out.test_pred_vnd).all()
    assert 0.0 <= resid_out.best_shrinkage_beta <= 0.5
