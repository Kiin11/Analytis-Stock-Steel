"""Unified CLI runner for Phase 3 Tasks T3.5 (Optuna) & T3.6 (Ablation + EXP-12 Residual)."""

from __future__ import annotations

import argparse
import copy
import gc
import json
import sys
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import torch

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.evaluation.statistical_tests import diebold_mariano_test
from src.features.splitter import load_split_artifacts
from src.models.proposed.dual_branch_net import (
    build_dual_branch_dataset,
    run_proposed_and_ablation_experiments,
    train_dual_branch_model,
)
from src.models.proposed.optuna_tuner import fit_validation_residual_booster, run_optuna_study
from src.utils.config import load_yaml_config, resolve_project_path
from src.utils.logger import get_logger
from src.utils.seed import set_global_seed

logger = get_logger(__name__)


def _load_benchmark_predictions(baselines_dir: Path) -> dict[str, np.ndarray]:
    """Load Test predictions from T3.1 and T3.2 for Diebold-Mariano comparison."""
    benchmarks: dict[str, np.ndarray] = {}
    t31_path = baselines_dir / "baseline_test_predictions.parquet"
    t32_path = baselines_dir / "dl_single_test_predictions.parquet"

    if t31_path.exists():
        df31 = pd.read_parquet(t31_path)
        for col, key in (
            ("pred_Naive_RW", "naive"),
            ("pred_ARIMA", "arima"),
            ("pred_RandomForest", "rf"),
        ):
            if col in df31.columns:
                benchmarks[key] = df31[col].to_numpy(dtype=np.float64)

    if t32_path.exists():
        df32 = pd.read_parquet(t32_path)
        if "pred_BiLSTM" in df32.columns:
            benchmarks["bilstm"] = df32["pred_BiLSTM"].to_numpy(dtype=np.float64)

    return benchmarks


def _attach_t33_dm_tests(
    ablation_test_df: pd.DataFrame,
    y_test_true: np.ndarray,
    test_preds: dict[str, np.ndarray],
    benchmarks: dict[str, np.ndarray],
) -> pd.DataFrame:
    """Attach Diebold-Mariano statistics against Naive_RW, ARIMA, RandomForest, and BiLSTM."""
    out = ablation_test_df.copy()
    for key, bench_arr in benchmarks.items():
        stats_list: list[float] = []
        p_list: list[float] = []
        for model_name in out["model"]:
            res = diebold_mariano_test(
                y_test_true,
                test_preds[model_name],
                bench_arr,
                h=1,
                power=2,
            )
            stats_list.append(float(res["dm_stat"]))
            p_list.append(float(res["p_value_two_sided"]))
        out[f"dm_stat_vs_{key}"] = stats_list
        out[f"dm_p_vs_{key}"] = p_list
    return out


def _plot_proposed_vs_baselines(
    test_dates: pd.Series,
    y_test_true: np.ndarray,
    best_proposed_name: str,
    best_proposed_pred: np.ndarray,
    benchmarks: dict[str, np.ndarray],
    out_path: Path,
    dpi: int = 300,
) -> Path:
    """Plot actual HPG Test closing price vs Proposed Dual-Branch and key baselines."""
    sns.set_theme(style="whitegrid", context="paper")
    dates = pd.to_datetime(test_dates)

    fig, ax = plt.subplots(figsize=(14, 6))
    ax.plot(dates, y_test_true, label="Actual HPG Next-Day Close", color="#111111", linewidth=2.1)
    ax.plot(
        dates,
        best_proposed_pred,
        label=f"{best_proposed_name} (Proposed)",
        color="#d62728",
        linewidth=1.7,
    )

    if "bilstm" in benchmarks:
        ax.plot(
            dates,
            benchmarks["bilstm"],
            label="BiLSTM (T3.3)",
            color="#1f77b4",
            linestyle="--",
            linewidth=1.2,
        )
    if "arima" in benchmarks:
        ax.plot(
            dates,
            benchmarks["arima"],
            label="ARIMA (T3.1)",
            color="#2ca02c",
            linestyle=":",
            linewidth=1.2,
        )
    if "rf" in benchmarks:
        ax.plot(
            dates,
            benchmarks["rf"],
            label="RandomForest (T3.2)",
            color="#ff7f0e",
            linestyle="-.",
            linewidth=1.1,
        )

    ax.set_title("HPG Test Set Forecast: Proposed Dual-Branch Hybrid Net vs. Baselines", fontweight="bold")
    ax.set_xlabel("Anchor Trade Date")
    ax.set_ylabel("Next-Day Close Price (VND)")
    ax.legend(loc="upper left", ncol=3, frameon=True)
    fig.autofmt_xdate(rotation=25)
    fig.tight_layout()
    fig.savefig(out_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    return out_path


def _plot_ablation_comparison(ablation_test_df: pd.DataFrame, out_path: Path, dpi: int = 300) -> Path:
    """Plot Ablation Study RMSE, MAE, MAPE, and Binary Directional Accuracy."""
    sns.set_theme(style="whitegrid", context="paper")
    df = ablation_test_df.sort_values("rmse", ascending=True).reset_index(drop=True)

    fig, axes = plt.subplots(2, 2, figsize=(14, 8.5))
    specs = [
        ("rmse", "Test RMSE (VND) - Lower is Better", "#d62728"),
        ("mae", "Test MAE (VND) - Lower is Better", "#1f77b4"),
        ("mape", "Test MAPE (%) - Lower is Better", "#2ca02c"),
        ("da_binary", "Test Binary Directional Accuracy - Higher is Better", "#9467bd"),
    ]
    for ax, (col, title, color) in zip(axes.ravel(), specs):
        bars = ax.bar(df["model"], df[col], color=color, alpha=0.88)
        ax.set_title(title, fontweight="bold")
        ax.tick_params(axis="x", rotation=22)
        for bar in bars:
            val = float(bar.get_height())
            fmt = (
                f"{val:.2f}%"
                if col == "mape"
                else (f"{val:.3f}" if col == "da_binary" else f"{val:,.1f}")
            )
            ax.text(
                bar.get_x() + bar.get_width() / 2.0,
                val,
                fmt,
                ha="center",
                va="bottom",
                fontsize=8.5,
            )

    fig.suptitle("Task T3.6 Ablation & Residual Study on HPG Test Set (Optuna-Tuned)", fontsize=13, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(out_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    return out_path


def _plot_attention_heatmap(
    test_dates: pd.Series,
    temporal_weights: np.ndarray,
    branch_weights: np.ndarray,
    variant_name: str,
    out_path: Path,
    dpi: int = 300,
) -> Path:
    """Plot XAI Temporal Attention Heatmap and Branch Gate Weights on the Test set."""
    sns.set_theme(style="whitegrid", context="paper")
    n_test, win_len = temporal_weights.shape
    lag_labels = [f"t-{win_len - 1 - i}" if i < win_len - 1 else "t" for i in range(win_len)]

    step = max(1, n_test // 60)
    idx_sub = np.arange(0, n_test, step)
    date_strs = pd.to_datetime(test_dates).dt.strftime("%Y-%m-%d").to_numpy()[idx_sub]
    w_sub = temporal_weights[idx_sub].T

    fig, axes = plt.subplots(1, 2, figsize=(15, 5.5), gridspec_kw={"width_ratios": [2.2, 1.0]})

    im = axes[0].imshow(w_sub, aspect="auto", cmap="YlOrRd", origin="lower")
    axes[0].set_yticks(np.arange(win_len))
    axes[0].set_yticklabels(lag_labels, fontsize=7.5)
    xtick_pos = np.linspace(0, len(idx_sub) - 1, min(8, len(idx_sub)), dtype=int)
    axes[0].set_xticks(xtick_pos)
    axes[0].set_xticklabels(date_strs[xtick_pos], rotation=25, fontsize=8)
    axes[0].set_title(f"Temporal Attention Weights ({variant_name}, L={win_len})", fontweight="bold")
    axes[0].set_xlabel("Test Anchor Trade Date")
    axes[0].set_ylabel("Historical Lag Inside Window")
    fig.colorbar(im, ax=axes[0], fraction=0.04, pad=0.03, label="Attention Weight")

    if branch_weights.shape[1] == 2:
        mean_bw = branch_weights.mean(axis=0)
        std_bw = branch_weights.std(axis=0)
        labels = ["Spatial Branch\n(1D-CNN/TCN)", "Temporal Branch\n(WT/VMD Bi-LSTM)"]
        bars = axes[1].bar(
            labels, mean_bw, yerr=std_bw, capsize=5, color=["#ff7f0e", "#1f77b4"], alpha=0.88
        )
        axes[1].set_ylim(0.0, 1.0)
        axes[1].set_title("Mean Branch Fusion Gate Weights", fontweight="bold")
        axes[1].set_ylabel("Gate Weight")
        for bar, val in zip(bars, mean_bw):
            axes[1].text(
                bar.get_x() + bar.get_width() / 2.0,
                val + 0.03,
                f"{val:.3f}",
                ha="center",
                va="bottom",
                fontweight="bold",
            )
    else:
        mean_tw = temporal_weights.mean(axis=0)
        axes[1].plot(lag_labels, mean_tw, marker="o", color="#d62728")
        axes[1].tick_params(axis="x", rotation=45)
        axes[1].set_title("Mean Temporal Attention Profile", fontweight="bold")

    fig.suptitle(
        "Explainable AI (XAI): Dual-Branch Attention Weights on HPG Test Set",
        fontsize=13,
        fontweight="bold",
    )
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(out_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    return out_path


def _plot_master_leaderboard(master_df: pd.DataFrame, out_path: Path, dpi: int = 300) -> Path:
    """Plot horizontal RMSE leaderboard across all Phase 3 models (T3.1..T3.6)."""
    sns.set_theme(style="whitegrid", context="paper")
    df = (
        master_df[master_df["model"] != "SVR"]
        .sort_values("rmse", ascending=True)
        .reset_index(drop=True)
    )

    family_colors = {
        "Proposed": "#d62728",
        "Ablation": "#9467bd",
        "Single DL": "#2ca02c",
        "Statistical": "#1f77b4",
        "Classical ML": "#ff7f0e",
    }
    colors = [family_colors.get(fam, "#7f7f7f") for fam in df["family"]]

    fig, ax = plt.subplots(figsize=(12, 6.8))
    bars = ax.barh(df["model"][::-1], df["rmse"][::-1], color=colors[::-1], alpha=0.9)
    for bar in bars:
        w = float(bar.get_width())
        ax.text(
            w + 5.0,
            bar.get_y() + bar.get_height() / 2.0,
            f"{w:,.2f} VND",
            va="center",
            fontsize=8.5,
        )

    ax.set_title(
        "Phase 3 Master Leaderboard: Test RMSE (VND) (SVR=6,150.60 omitted for scale)",
        fontweight="bold",
    )
    ax.set_xlabel("Test RMSE (VND) - Lower is Better")
    ax.set_xlim(0, float(df["rmse"].max()) * 1.15)
    fig.tight_layout()
    fig.savefig(out_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    return out_path


def run_phase3_proposed(
    models_config_path: str | Path = "models_config.yaml",
    features_config_path: str | Path = "features_config.yaml",
    n_trials: int = 30,
    skip_optuna: bool = False,
) -> dict[str, Any]:
    """Execute Tasks T3.5 (Optuna) & T3.6 (Ablation + EXP-12 + Sensitivity) end-to-end."""
    models_cfg = load_yaml_config(models_config_path)
    features_cfg = load_yaml_config(features_config_path)

    seed = int(models_cfg.get("reproducibility", {}).get("global_seed", 42))
    set_global_seed(seed)

    splits_dir = features_cfg["split"].get("output_dir", "data/processed/splits")
    split_artifacts = load_split_artifacts(splits_dir)
    metadata = split_artifacts["metadata"]

    baselines_dir = resolve_project_path(
        models_cfg.get("baselines", {}).get("evaluation", {}).get("output_dir", "experiments/baselines")
    )
    out_dir = resolve_project_path(
        models_cfg["proposed_dual_branch"].get("output_dir", "experiments/proposed")
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    dpi = int(models_cfg["proposed_dual_branch"].get("figure_dpi", 300))

    price_col = str(metadata.get("price_col", "hpg_close"))
    target_col = str(metadata.get("target_col", "target_next_close"))
    threshold = float(
        models_cfg.get("baselines", {}).get("evaluation", {}).get("direction_threshold", 0.005)
    )

    best_hp_path = resolve_project_path("configs/best_hyperparams.yaml")
    if not skip_optuna or not best_hp_path.exists():
        optuna_res = run_optuna_study(
            split_artifacts=split_artifacts,
            models_cfg=models_cfg,
            models_config_path=models_config_path,
            features_config_path=features_config_path,
            n_trials=int(n_trials),
            tuning_max_epochs=22,
            tuning_patience=5,
            seed=seed,
        )
        best_hp_payload = load_yaml_config(optuna_res.best_config_path)
    else:
        logger.info("Skipping Optuna search; loading existing %s", best_hp_path)
        best_hp_payload = load_yaml_config(best_hp_path)

    tuned_models_cfg = copy.deepcopy(models_cfg)
    tuned_models_cfg["proposed_dual_branch"] = best_hp_payload["proposed_dual_branch"]
    tuned_proposed_cfg = tuned_models_cfg["proposed_dual_branch"]
    best_L = int(tuned_proposed_cfg["default_lookback"])

    logger.info("Running Task T3.6 Ablation Study using T3.5 best config (L*=%d)...", best_L)
    exp_res = run_proposed_and_ablation_experiments(
        split_artifacts=split_artifacts,
        models_cfg=tuned_models_cfg,
        models_config_path=models_config_path,
        features_config_path=features_config_path,
        seed=seed,
        fixed_lookback=best_L,
    )

    # Run EXP-12: Validation/OOF Residual Fitting on Proposed_Full_VMD (Core Rule 5)
    best_vmd_out = exp_res.trained_outputs["Proposed_Full_VMD"]
    resid_out = fit_validation_residual_booster(
        split_artifacts=split_artifacts,
        base_output=best_vmd_out,
        direction_threshold=threshold,
        seed=seed,
    )
    exp_res.val_predictions[resid_out.variant_name] = resid_out.val_pred_vnd
    exp_res.test_predictions[resid_out.variant_name] = resid_out.test_pred_vnd

    resid_order = f"L={best_L}, VMD+XGB_Res(beta={resid_out.best_shrinkage_beta:.1f})"
    ablation_val_df = pd.concat(
        [
            exp_res.ablation_val_df,
            pd.DataFrame(
                [
                    {
                        "model": resid_out.variant_name,
                        "family": "Proposed",
                        "order": resid_order,
                        "elapsed_sec": best_vmd_out.elapsed_sec + resid_out.elapsed_sec,
                        **resid_out.val_metrics,
                    }
                ]
            ),
        ],
        axis=0,
        ignore_index=True,
    ).sort_values("rmse", ascending=True).reset_index(drop=True)

    ablation_test_raw_df = pd.concat(
        [
            exp_res.ablation_test_df,
            pd.DataFrame(
                [
                    {
                        "model": resid_out.variant_name,
                        "family": "Proposed",
                        "order": resid_order,
                        "elapsed_sec": best_vmd_out.elapsed_sec + resid_out.elapsed_sec,
                        **resid_out.test_metrics,
                    }
                ]
            ),
        ],
        axis=0,
        ignore_index=True,
    )

    # Compute complete Lookback Sensitivity L in {10, 20, 60} using T3.5 tuned hyperparameters
    # (L=10 is EXP-11 reference; L=20 is EXP-16; L=60 is EXP-17)
    include_velocity = bool(tuned_proposed_cfg.get("include_decomp_velocity", True))
    sensitivity_rows: list[dict[str, Any]] = []
    for win_len in (10, 20, 60):
        if win_len == best_L:
            sens_out = best_vmd_out
        else:
            gc.collect()
            dual_ds = build_dual_branch_dataset(
                split_artifacts=split_artifacts,
                window_size=win_len,
                decomp_method="vmd",
                use_decomp=True,
                include_velocity=include_velocity,
                models_config_path=models_config_path,
                features_config_path=features_config_path,
            )
            sens_out = train_dual_branch_model(
                variant_name=f"Sensitivity_VMD_L{win_len}",
                dual_ds=dual_ds,
                scaler_y=split_artifacts["scaler_y"],
                proposed_cfg=tuned_proposed_cfg,
                use_spatial=True,
                use_decomp=True,
                use_attention=True,
                direction_threshold=threshold,
                seed=seed,
            )
        exp_res.test_predictions[f"Sensitivity_VMD_L{win_len}"] = sens_out.test_pred_vnd
        sensitivity_rows.append(
            {
                "model": f"Sensitivity_VMD_L{win_len}",
                "window_size": win_len,
                "elapsed_sec": sens_out.elapsed_sec,
                **sens_out.test_metrics,
            }
        )
    pd.DataFrame(sensitivity_rows).to_csv(out_dir / "proposed_sensitivity_test.csv", index=False)

    test_raw = split_artifacts["test_raw"]
    y_test_true = test_raw[target_col].to_numpy(dtype=np.float64)
    benchmarks = _load_benchmark_predictions(baselines_dir)

    ablation_test_df = (
        _attach_t33_dm_tests(
            ablation_test_raw_df,
            y_test_true=y_test_true,
            test_preds=exp_res.test_predictions,
            benchmarks=benchmarks,
        )
        .sort_values("rmse", ascending=True)
        .reset_index(drop=True)
    )

    exp_res.lookback_grid_df.to_csv(out_dir / "proposed_lookback_validation_grid.csv", index=False)
    ablation_val_df.to_csv(out_dir / "ablation_validation_metrics.csv", index=False)
    ablation_test_df.to_csv(out_dir / "ablation_test_metrics.csv", index=False)
    exp_res.training_history_df.to_csv(out_dir / "proposed_training_history.csv", index=False)

    preds_df = pd.DataFrame(
        {
            "trade_date": pd.to_datetime(test_raw["trade_date"]).dt.strftime("%Y-%m-%d"),
            "current_close_vnd": test_raw[price_col].to_numpy(dtype=np.float64),
            "actual_next_close_vnd": y_test_true,
        }
    )
    for v_name, arr in exp_res.test_predictions.items():
        preds_df[f"pred_{v_name}"] = arr
    preds_df.to_csv(out_dir / "proposed_test_predictions.csv", index=False)
    preds_df.to_parquet(
        out_dir / "proposed_test_predictions.parquet", index=False, engine="pyarrow"
    )

    ckpt_dir = out_dir / "saved_models"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    for v_name, out_obj in exp_res.trained_outputs.items():
        slug = v_name.lower()
        torch.save(
            {
                "variant_name": v_name,
                "decomp_method": out_obj.decomp_method,
                "window_size": out_obj.window_size,
                "use_spatial": out_obj.use_spatial,
                "use_decomp": out_obj.use_decomp,
                "use_attention": out_obj.use_attention,
                "best_epoch": out_obj.best_epoch,
                "state_dict": out_obj.model.state_dict(),
                "proposed_params": tuned_proposed_cfg,
            },
            ckpt_dir / f"{slug}_L{out_obj.window_size}.pt",
        )

    best_proposed_name = "Proposed_Full_VMD"
    best_out = exp_res.trained_outputs[best_proposed_name]

    np.savez_compressed(
        out_dir / "proposed_attention_weights_test.npz",
        test_dates=pd.to_datetime(test_raw["trade_date"]).dt.strftime("%Y-%m-%d").to_numpy(dtype=str),
        temporal_weights=best_out.test_temporal_weights,
        branch_weights=best_out.test_branch_weights,
    )
    win_len = best_out.window_size
    lag_labels = [f"t-{win_len - 1 - i}" if i < win_len - 1 else "t" for i in range(win_len)]
    pd.DataFrame(
        {
            "lag": lag_labels,
            "mean_temporal_weight": best_out.test_temporal_weights.mean(axis=0),
            "std_temporal_weight": best_out.test_temporal_weights.std(axis=0),
        }
    ).to_csv(out_dir / "proposed_attention_summary.csv", index=False)

    shared_cols = [
        "model",
        "family",
        "order",
        "elapsed_sec",
        "rmse",
        "mae",
        "mape",
        "r2",
        "da_3class",
        "da_binary",
        "f1_macro",
        "f1_weighted",
        "mcc",
    ]
    combined_prev_path = baselines_dir / "all_baselines_combined_test_metrics.csv"
    if combined_prev_path.exists():
        prev_df = pd.read_csv(combined_prev_path)[shared_cols]
        master_df = (
            pd.concat([prev_df, ablation_test_df[shared_cols]], axis=0, ignore_index=True)
            .sort_values("rmse", ascending=True)
            .reset_index(drop=True)
        )
    else:
        master_df = ablation_test_df[shared_cols].copy()
    master_df.to_csv(out_dir / "phase3_master_leaderboard_test.csv", index=False)

    _plot_proposed_vs_baselines(
        test_dates=test_raw["trade_date"],
        y_test_true=y_test_true,
        best_proposed_name=best_proposed_name,
        best_proposed_pred=best_out.test_pred_vnd,
        benchmarks=benchmarks,
        out_path=out_dir / "proposed_vs_baselines_test_forecast.png",
        dpi=dpi,
    )
    _plot_ablation_comparison(
        ablation_test_df=ablation_test_df,
        out_path=out_dir / "ablation_study_comparison.png",
        dpi=dpi,
    )
    _plot_attention_heatmap(
        test_dates=test_raw["trade_date"],
        temporal_weights=best_out.test_temporal_weights,
        branch_weights=best_out.test_branch_weights,
        variant_name=best_proposed_name,
        out_path=out_dir / "attention_weights_heatmap.png",
        dpi=dpi,
    )
    _plot_master_leaderboard(
        master_df=master_df,
        out_path=out_dir / "phase3_full_leaderboard_rmse.png",
        dpi=dpi,
    )

    summary_payload = {
        "seed": seed,
        "train_rows": int(metadata["train_rows"]),
        "val_rows": int(metadata["val_rows"]),
        "test_rows": int(metadata["test_rows"]),
        "optuna_best_params": best_hp_payload.get("best_params", {}),
        "optuna_best_val_rmse_vnd": best_hp_payload.get("best_val_rmse_vnd"),
        "best_val_decomp_method": "vmd",
        "best_val_lookback": best_L,
        "best_val_proposed_model": best_proposed_name,
        "residual_booster_beta": resid_out.best_shrinkage_beta,
        "residual_booster_backend": resid_out.backend,
        "mean_branch_weights": best_out.test_branch_weights.mean(axis=0).tolist(),
        "ablation_test_metrics": ablation_test_df.to_dict(orient="records"),
    }
    (out_dir / "proposed_summary.json").write_text(
        json.dumps(summary_payload, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    logger.info("Phase 3 Tasks T3.5 & T3.6 complete -> %s", out_dir)
    for row in ablation_test_df.to_dict(orient="records"):
        dm_bilstm = row.get("dm_p_vs_bilstm", float("nan"))
        logger.info(
            "%-26s | RMSE=%7.2f | MAE=%7.2f | MAPE=%.3f%% | R2=%.4f | DA3=%.3f | DA_bin=%.3f | MCC=%.3f | DM_p(vs BiLSTM)=%.4f",
            row["model"],
            row["rmse"],
            row["mae"],
            row["mape"],
            row["r2"],
            row["da_3class"],
            row["da_binary"],
            row["mcc"],
            dm_bilstm,
        )

    return summary_payload


def main() -> None:
    """CLI entrypoint for Tasks T3.5 & T3.6."""
    parser = argparse.ArgumentParser(
        description="Run Tasks T3.5 (Optuna) & T3.6 (Ablation Study + EXP-12)."
    )
    parser.add_argument("--models-config", type=str, default="models_config.yaml")
    parser.add_argument("--features-config", type=str, default="features_config.yaml")
    parser.add_argument("--n-trials", type=int, default=30)
    parser.add_argument("--skip-optuna", action="store_true")
    args = parser.parse_args()

    run_phase3_proposed(
        models_config_path=args.models_config,
        features_config_path=args.features_config,
        n_trials=args.n_trials,
        skip_optuna=args.skip_optuna,
    )


if __name__ == "__main__":
    main()
