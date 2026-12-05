"""Unified CLI runner for Phase 3 Task T3.2 (Single Deep Learning Baselines)."""

from __future__ import annotations

import argparse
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
from src.models.baselines.dl_single import run_dl_single_baselines
from src.utils.config import load_yaml_config, resolve_project_path
from src.utils.logger import get_logger
from src.utils.seed import set_global_seed

logger = get_logger(__name__)


def _attach_t32_dm_tests(
    dl_test_df: pd.DataFrame,
    y_test_true: np.ndarray,
    dl_test_preds: dict[str, np.ndarray],
    t31_preds_df: pd.DataFrame | None,
) -> pd.DataFrame:
    """Attach Diebold-Mariano statistics against Naive_RW, ARIMA, and RandomForest."""
    out = dl_test_df.copy()
    if t31_preds_df is None:
        return out

    benchmarks = {
        "naive": "pred_Naive_RW",
        "arima": "pred_ARIMA",
        "rf": "pred_RandomForest",
    }
    for key, col in benchmarks.items():
        if col not in t31_preds_df.columns:
            continue
        bench_arr = t31_preds_df[col].to_numpy(dtype=np.float64)
        stats_list: list[float] = []
        p_list: list[float] = []
        for model_name in out["model"]:
            res = diebold_mariano_test(
                y_test_true,
                dl_test_preds[model_name],
                bench_arr,
                h=1,
                power=2,
            )
            stats_list.append(float(res["dm_stat"]))
            p_list.append(float(res["p_value_two_sided"]))
        out[f"dm_stat_vs_{key}"] = stats_list
        out[f"dm_p_vs_{key}"] = p_list
    return out


def _plot_learning_curves(history_df: pd.DataFrame, out_path: Path, dpi: int = 300) -> Path:
    """Plot Train Huber Loss and Validation RMSE across epochs for all 4 DL architectures."""
    sns.set_theme(style="whitegrid", context="paper")
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    for model_name, grp in history_df.groupby("model"):
        ordered = grp.sort_values("epoch")
        win = int(ordered["window_size"].iloc[0])
        label = f"{model_name} (L*={win})"
        axes[0].plot(ordered["epoch"], ordered["train_loss"], linewidth=1.6, label=label)
        axes[1].plot(ordered["epoch"], ordered["val_rmse_vnd"], linewidth=1.6, label=label)

    axes[0].set_title("Training Huber Loss Convergence", fontweight="bold")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Scaled Huber Loss")
    axes[0].legend(frameon=True)

    axes[1].set_title("Validation RMSE (VND) & Early Stopping", fontweight="bold")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Validation RMSE (VND)")
    axes[1].legend(frameon=True)

    fig.suptitle("Task T3.2 Single Deep Learning Training Curves", fontsize=13, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(out_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    return out_path


def _plot_dl_test_forecast(
    test_dates: pd.Series,
    y_test_true: np.ndarray,
    test_preds: dict[str, np.ndarray],
    out_path: Path,
    dpi: int = 300,
) -> Path:
    """Plot actual HPG Test closing price against LSTM, BiLSTM, GRU, and 1D-CNN forecasts."""
    sns.set_theme(style="whitegrid", context="paper")
    dates = pd.to_datetime(test_dates)

    fig, ax = plt.subplots(figsize=(14, 6))
    ax.plot(dates, y_test_true, label="Actual HPG Next-Day Close", color="#111111", linewidth=2.0)

    styles = {
        "LSTM": ("#1f77b4", "--"),
        "BiLSTM": ("#d62728", "-"),
        "GRU": ("#2ca02c", "-."),
        "1D-CNN": ("#9467bd", ":"),
    }
    for name, (color, ls) in styles.items():
        if name in test_preds:
            ax.plot(dates, test_preds[name], label=name, color=color, linestyle=ls, linewidth=1.4)

    ax.set_title("HPG Test Set Forecast: Single Deep Learning Baselines (Task T3.2)", fontweight="bold")
    ax.set_xlabel("Anchor Trade Date")
    ax.set_ylabel("Next-Day Close Price (VND)")
    ax.legend(loc="upper left", ncol=3, frameon=True)
    fig.autofmt_xdate(rotation=25)
    fig.tight_layout()
    fig.savefig(out_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    return out_path


def _plot_dl_lookback_sensitivity(
    lookback_grid_df: pd.DataFrame,
    out_path: Path,
    dpi: int = 300,
) -> Path:
    """Plot Validation RMSE across lookback windows L in {10, 20, 60} for Single DL models."""
    sns.set_theme(style="whitegrid", context="paper")
    fig, ax = plt.subplots(figsize=(9, 5))

    for model_name, grp in lookback_grid_df.groupby("model"):
        ordered = grp.sort_values("window_size")
        ax.plot(
            ordered["window_size"],
            ordered["val_rmse"],
            marker="o",
            linewidth=2.0,
            label=model_name,
        )

    ax.set_xticks(sorted(lookback_grid_df["window_size"].unique()))
    ax.set_title("Single DL Look-Back Window Sensitivity on Validation Set", fontweight="bold")
    ax.set_xlabel("Look-Back Window Size (L Trading Sessions)")
    ax.set_ylabel("Validation RMSE (VND)")
    ax.legend(frameon=True)
    fig.tight_layout()
    fig.savefig(out_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    return out_path


def _plot_combined_comparison(
    combined_df: pd.DataFrame,
    out_path: Path,
    dpi: int = 300,
) -> Path:
    """Plot combined Test RMSE & 3-Class Directional Accuracy across T3.1 + T3.2 baselines."""
    sns.set_theme(style="whitegrid", context="paper")
    df = combined_df.sort_values("rmse", ascending=True).reset_index(drop=True)

    family_colors = {
        "Statistical": "#1f77b4",
        "Classical ML": "#ff7f0e",
        "Single DL": "#2ca02c",
    }
    colors = [family_colors.get(fam, "#7f7f7f") for fam in df["family"]]

    fig, axes = plt.subplots(1, 2, figsize=(15, 5.5))
    bars0 = axes[0].bar(df["model"], df["rmse"], color=colors, alpha=0.88)
    axes[0].set_title("Test RMSE (VND) Across All Baselines (Lower is Better)", fontweight="bold")
    axes[0].tick_params(axis="x", rotation=25)
    for bar in bars0:
        val = float(bar.get_height())
        axes[0].text(
            bar.get_x() + bar.get_width() / 2.0,
            val,
            f"{val:,.0f}",
            ha="center",
            va="bottom",
            fontsize=8,
        )

    bars1 = axes[1].bar(df["model"], df["da_3class"], color=colors, alpha=0.88)
    axes[1].set_title(
        "Test 3-Class Directional Accuracy (Higher is Better)", fontweight="bold"
    )
    axes[1].tick_params(axis="x", rotation=25)
    for bar in bars1:
        val = float(bar.get_height())
        axes[1].text(
            bar.get_x() + bar.get_width() / 2.0,
            val,
            f"{val:.3f}",
            ha="center",
            va="bottom",
            fontsize=8,
        )

    fig.suptitle(
        "Phase 3 Baselines Comparison: Statistical (T3.1) vs. Classical ML (T3.1) vs. Single DL (T3.2)",
        fontsize=12.5,
        fontweight="bold",
    )
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(out_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    return out_path


def run_phase3_dl_single(
    models_config_path: str | Path = "models_config.yaml",
    features_config_path: str | Path = "features_config.yaml",
) -> dict[str, Any]:
    """Execute Task T3.2 end-to-end and persist metrics, predictions, checkpoints, and charts."""
    models_cfg = load_yaml_config(models_config_path)
    features_cfg = load_yaml_config(features_config_path)

    seed = int(models_cfg.get("reproducibility", {}).get("global_seed", 42))
    set_global_seed(seed)

    splits_dir = features_cfg["split"].get("output_dir", "data/processed/splits")
    split_artifacts = load_split_artifacts(splits_dir)
    metadata = split_artifacts["metadata"]

    baselines_cfg = models_cfg.get("baselines", {})
    eval_cfg = baselines_cfg.get("evaluation", {})
    out_dir = resolve_project_path(eval_cfg.get("output_dir", "experiments/baselines"))
    out_dir.mkdir(parents=True, exist_ok=True)
    dpi = int(eval_cfg.get("figure_dpi", 300))

    price_col = str(metadata.get("price_col", "hpg_close"))
    target_col = str(metadata.get("target_col", "target_next_close"))

    logger.info("Running Task T3.2 Single DL Baselines (LSTM, BiLSTM, GRU, 1D-CNN)...")
    dl_res = run_dl_single_baselines(
        split_artifacts=split_artifacts,
        models_cfg=models_cfg,
        seed=seed,
    )

    test_raw = split_artifacts["test_raw"]
    y_test_true = test_raw[target_col].to_numpy(dtype=np.float64)

    t31_preds_path = out_dir / "baseline_test_predictions.parquet"
    t31_preds_df = pd.read_parquet(t31_preds_path) if t31_preds_path.exists() else None

    dl_val_df = dl_res.val_metrics_df.sort_values("rmse", ascending=True).reset_index(drop=True)
    dl_test_df = (
        _attach_t32_dm_tests(
            dl_res.test_metrics_df,
            y_test_true=y_test_true,
            dl_test_preds=dl_res.test_predictions,
            t31_preds_df=t31_preds_df,
        )
        .sort_values("rmse", ascending=True)
        .reset_index(drop=True)
    )

    dl_res.lookback_grid_df.to_csv(out_dir / "dl_single_lookback_validation_grid.csv", index=False)
    dl_val_df.to_csv(out_dir / "dl_single_validation_metrics.csv", index=False)
    dl_test_df.to_csv(out_dir / "dl_single_test_metrics.csv", index=False)
    dl_res.training_history_df.to_csv(out_dir / "dl_single_training_history.csv", index=False)

    preds_df = pd.DataFrame(
        {
            "trade_date": pd.to_datetime(test_raw["trade_date"]).dt.strftime("%Y-%m-%d"),
            "current_close_vnd": test_raw[price_col].to_numpy(dtype=np.float64),
            "actual_next_close_vnd": y_test_true,
        }
    )
    for arch_name, arr in dl_res.test_predictions.items():
        preds_df[f"pred_{arch_name}"] = arr
    preds_df.to_csv(out_dir / "dl_single_test_predictions.csv", index=False)
    preds_df.to_parquet(
        out_dir / "dl_single_test_predictions.parquet", index=False, engine="pyarrow"
    )

    # Save PyTorch checkpoints
    ckpt_dir = out_dir / "saved_models"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    for arch_name, model in dl_res.best_models.items():
        slug = arch_name.lower().replace("-", "_")
        best_L = dl_res.best_lookbacks[arch_name]
        torch.save(
            {
                "arch_name": arch_name,
                "window_size": best_L,
                "best_epoch": dl_res.best_epochs[arch_name],
                "state_dict": model.state_dict(),
                "dl_params": baselines_cfg.get("dl_params", {}),
            },
            ckpt_dir / f"{slug}_L{best_L}.pt",
        )

    # Merge T3.1 + T3.2 combined test metrics table if T3.1 exists
    t31_test_path = out_dir / "baseline_test_metrics.csv"
    combined_df = dl_test_df
    if t31_test_path.exists():
        t31_test_df = pd.read_csv(t31_test_path)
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
        combined_df = (
            pd.concat([t31_test_df[shared_cols], dl_test_df[shared_cols]], axis=0, ignore_index=True)
            .sort_values("rmse", ascending=True)
            .reset_index(drop=True)
        )
        combined_df.to_csv(out_dir / "all_baselines_combined_test_metrics.csv", index=False)

    # Diagnostic figures
    _plot_learning_curves(
        history_df=dl_res.training_history_df,
        out_path=out_dir / "dl_single_learning_curves.png",
        dpi=dpi,
    )
    _plot_dl_test_forecast(
        test_dates=test_raw["trade_date"],
        y_test_true=y_test_true,
        test_preds=dl_res.test_predictions,
        out_path=out_dir / "dl_single_test_price_forecast.png",
        dpi=dpi,
    )
    _plot_dl_lookback_sensitivity(
        lookback_grid_df=dl_res.lookback_grid_df,
        out_path=out_dir / "dl_single_lookback_sensitivity.png",
        dpi=dpi,
    )
    _plot_combined_comparison(
        combined_df=combined_df,
        out_path=out_dir / "all_baselines_t31_t32_comparison.png",
        dpi=dpi,
    )

    summary_payload = {
        "seed": seed,
        "train_rows": int(metadata["train_rows"]),
        "val_rows": int(metadata["val_rows"]),
        "test_rows": int(metadata["test_rows"]),
        "best_lookbacks": dl_res.best_lookbacks,
        "best_epochs": dl_res.best_epochs,
        "best_val_dl_model": str(dl_val_df.iloc[0]["model"]),
        "best_test_dl_model": str(dl_test_df.iloc[0]["model"]),
        "test_metrics": dl_test_df.to_dict(orient="records"),
    }
    (out_dir / "dl_single_summary.json").write_text(
        json.dumps(summary_payload, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    logger.info("Phase 3 Task T3.2 complete -> %s", out_dir)
    for row in dl_test_df.to_dict(orient="records"):
        dm_arima = row.get("dm_p_vs_arima", float("nan"))
        logger.info(
            "%-7s | %s | RMSE=%7.2f | MAE=%7.2f | MAPE=%.3f%% | R2=%.4f | DA3=%.3f | F1=%.3f | MCC=%.3f | DM_p(vs ARIMA)=%.4f",
            row["model"],
            row["order"],
            row["rmse"],
            row["mae"],
            row["mape"],
            row["r2"],
            row["da_3class"],
            row["f1_macro"],
            row["mcc"],
            dm_arima,
        )

    return summary_payload


def main() -> None:
    """CLI entrypoint for Task T3.2 Single Deep Learning Baselines."""
    parser = argparse.ArgumentParser(description="Run Task T3.2 Single Deep Learning Baselines.")
    parser.add_argument("--models-config", type=str, default="models_config.yaml")
    parser.add_argument("--features-config", type=str, default="features_config.yaml")
    args = parser.parse_args()

    run_phase3_dl_single(
        models_config_path=args.models_config,
        features_config_path=args.features_config,
    )


if __name__ == "__main__":
    main()
