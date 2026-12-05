"""Unified CLI runner for Phase 3 Task T3.1 (Statistical & Classical ML Baselines)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import joblib
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.evaluation.statistical_tests import diebold_mariano_test
from src.features.splitter import load_split_artifacts
from src.models.baselines.ml_models import run_ml_baselines
from src.models.baselines.statistical import run_statistical_baselines
from src.utils.config import load_yaml_config, resolve_project_path
from src.utils.logger import get_logger
from src.utils.seed import set_global_seed

logger = get_logger(__name__)


def _attach_dm_tests(
    test_metrics_df: pd.DataFrame,
    y_test_true: np.ndarray,
    test_preds: dict[str, np.ndarray],
) -> pd.DataFrame:
    """Attach Diebold-Mariano test statistics vs. Naive_RW and ARIMA to test metrics."""
    out = test_metrics_df.copy()
    naive_preds = test_preds["Naive_RW"]
    arima_preds = test_preds["ARIMA"]

    dm_vs_naive_stat: list[float] = []
    dm_vs_naive_p: list[float] = []
    dm_vs_arima_stat: list[float] = []
    dm_vs_arima_p: list[float] = []

    for model_name in out["model"]:
        preds = test_preds[model_name]
        if model_name == "Naive_RW":
            dm_vs_naive_stat.append(0.0)
            dm_vs_naive_p.append(1.0)
        else:
            res_n = diebold_mariano_test(y_test_true, preds, naive_preds, h=1, power=2)
            dm_vs_naive_stat.append(float(res_n["dm_stat"]))
            dm_vs_naive_p.append(float(res_n["p_value_two_sided"]))

        if model_name == "ARIMA":
            dm_vs_arima_stat.append(0.0)
            dm_vs_arima_p.append(1.0)
        else:
            res_a = diebold_mariano_test(y_test_true, preds, arima_preds, h=1, power=2)
            dm_vs_arima_stat.append(float(res_a["dm_stat"]))
            dm_vs_arima_p.append(float(res_a["p_value_two_sided"]))

    out["dm_stat_vs_naive"] = dm_vs_naive_stat
    out["dm_p_vs_naive"] = dm_vs_naive_p
    out["dm_stat_vs_arima"] = dm_vs_arima_stat
    out["dm_p_vs_arima"] = dm_vs_arima_p
    return out


def _plot_test_price_forecast(
    test_dates: pd.Series,
    y_test_true: np.ndarray,
    test_preds: dict[str, np.ndarray],
    out_path: Path,
    dpi: int = 300,
) -> Path:
    """Plot actual HPG Test closing price against all baseline forecasts."""
    sns.set_theme(style="whitegrid", context="paper")
    dates = pd.to_datetime(test_dates)

    fig, ax = plt.subplots(figsize=(14, 6))
    ax.plot(dates, y_test_true, label="Actual HPG Next-Day Close", color="#111111", linewidth=2.0)

    palette = {
        "ARIMA": ("#1f77b4", "--"),
        "SARIMA": ("#17becf", ":"),
        "SVR": ("#ff7f0e", "-."),
        "RandomForest": ("#2ca02c", "--"),
        "XGBoost": ("#d62728", "-"),
    }
    for name, (color, style) in palette.items():
        if name in test_preds:
            ax.plot(dates, test_preds[name], label=name, color=color, linestyle=style, linewidth=1.3)

    ax.set_title("HPG Test Set Price Forecast: Statistical vs. Classical ML Baselines", fontweight="bold")
    ax.set_xlabel("Anchor Trade Date")
    ax.set_ylabel("Next-Day Close Price (VND)")
    ax.legend(loc="upper left", ncol=3, frameon=True)
    fig.autofmt_xdate(rotation=25)
    fig.tight_layout()
    fig.savefig(out_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    return out_path


def _plot_error_comparison(
    test_metrics_df: pd.DataFrame,
    out_path: Path,
    dpi: int = 300,
) -> Path:
    """Plot 2x2 bar charts comparing Test RMSE, MAE, MAPE, and Directional Accuracy."""
    sns.set_theme(style="whitegrid", context="paper")
    df = test_metrics_df.sort_values("rmse", ascending=True).reset_index(drop=True)

    fig, axes = plt.subplots(2, 2, figsize=(13, 8))
    specs = [
        ("rmse", "Test RMSE (VND) - Lower is Better", "#1f77b4"),
        ("mae", "Test MAE (VND) - Lower is Better", "#ff7f0e"),
        ("mape", "Test MAPE (%) - Lower is Better", "#2ca02c"),
        ("da_3class", "Test 3-Class Directional Accuracy - Higher is Better", "#9467bd"),
    ]

    for ax, (col, title, color) in zip(axes.ravel(), specs):
        bars = ax.bar(df["model"], df[col], color=color, alpha=0.88)
        ax.set_title(title, fontweight="bold")
        ax.tick_params(axis="x", rotation=20)
        for bar in bars:
            val = float(bar.get_height())
            fmt = f"{val:.2f}%" if col == "mape" else (f"{val:.3f}" if col == "da_3class" else f"{val:,.0f}")
            ax.text(
                bar.get_x() + bar.get_width() / 2.0,
                val,
                fmt,
                ha="center",
                va="bottom",
                fontsize=8.5,
            )

    fig.suptitle("Task T3.1 Baseline Performance Comparison on HPG Test Set", fontsize=13, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(out_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    return out_path


def _plot_lookback_sensitivity(
    lookback_grid_df: pd.DataFrame,
    out_path: Path,
    dpi: int = 300,
) -> Path:
    """Plot Validation RMSE across lookback windows L in {10, 20, 60} for ML models."""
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
    ax.set_title("Classical ML Look-Back Window Sensitivity on Validation Set", fontweight="bold")
    ax.set_xlabel("Look-Back Window Size (L Trading Sessions)")
    ax.set_ylabel("Validation RMSE (VND)")
    ax.legend(frameon=True)
    fig.tight_layout()
    fig.savefig(out_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    return out_path


def _plot_feature_importance(
    imp_df: pd.DataFrame,
    out_path: Path,
    dpi: int = 300,
    top_n: int = 15,
) -> Path:
    """Plot top-N feature importances for RandomForest and XGBoost baselines."""
    sns.set_theme(style="whitegrid", context="paper")
    tree_models = [m for m in ("RandomForest", "XGBoost") if m in set(imp_df["model"])]
    if not tree_models:
        tree_models = list(imp_df["model"].unique())[:2]

    fig, axes = plt.subplots(1, len(tree_models), figsize=(7 * len(tree_models), 6))
    if len(tree_models) == 1:
        axes = [axes]

    for ax, model_name in zip(axes, tree_models):
        top = imp_df[imp_df["model"] == model_name].head(top_n).iloc[::-1]
        ax.barh(top["feature"], top["importance"], color="#2ca02c" if model_name == "RandomForest" else "#d62728")
        ax.set_title(f"{model_name} - Top {top_n} Features", fontweight="bold")
        ax.set_xlabel("Normalized Importance")

    fig.suptitle("Classical ML Baseline Feature Importance (HPG)", fontsize=13, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(out_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    return out_path


def run_phase3_baselines(
    models_config_path: str | Path = "models_config.yaml",
    features_config_path: str | Path = "features_config.yaml",
) -> dict[str, Any]:
    """Execute Task T3.1 end-to-end and persist metrics, predictions, models, and charts."""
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

    logger.info("Running Task T3.1 Statistical Baselines (Naive_RW, ARIMA, SARIMA)...")
    stat_res = run_statistical_baselines(
        train_df=split_artifacts["train_raw"],
        val_df=split_artifacts["val_raw"],
        test_df=split_artifacts["test_raw"],
        models_cfg=models_cfg,
        price_col=price_col,
        target_col=target_col,
    )

    logger.info("Running Task T3.1 Classical ML Baselines (SVR, RandomForest, XGBoost)...")
    ml_res = run_ml_baselines(
        split_artifacts=split_artifacts,
        models_cfg=models_cfg,
        seed=seed,
    )

    test_raw = split_artifacts["test_raw"]
    y_test_true = test_raw[target_col].to_numpy(dtype=np.float64)
    combined_test_preds = {**stat_res.test_predictions, **ml_res.test_predictions}

    val_metrics_df = (
        pd.concat([stat_res.val_metrics_df, ml_res.val_metrics_df], axis=0, ignore_index=True)
        .sort_values("rmse", ascending=True)
        .reset_index(drop=True)
    )
    test_metrics_raw_df = pd.concat(
        [stat_res.test_metrics_df, ml_res.test_metrics_df], axis=0, ignore_index=True
    )
    test_metrics_df = (
        _attach_dm_tests(test_metrics_raw_df, y_test_true=y_test_true, test_preds=combined_test_preds)
        .sort_values("rmse", ascending=True)
        .reset_index(drop=True)
    )

    # Save tabular artifacts
    stat_res.arima_grid_df.to_csv(out_dir / "arima_order_grid.csv", index=False)
    stat_res.sarima_grid_df.to_csv(out_dir / "sarima_order_grid.csv", index=False)
    ml_res.lookback_grid_df.to_csv(out_dir / "ml_lookback_validation_grid.csv", index=False)
    val_metrics_df.to_csv(out_dir / "baseline_validation_metrics.csv", index=False)
    test_metrics_df.to_csv(out_dir / "baseline_test_metrics.csv", index=False)
    ml_res.feature_importance_df.to_csv(out_dir / "baseline_feature_importance.csv", index=False)

    preds_df = pd.DataFrame(
        {
            "trade_date": pd.to_datetime(test_raw["trade_date"]).dt.strftime("%Y-%m-%d"),
            "current_close_vnd": test_raw[price_col].to_numpy(dtype=np.float64),
            "actual_next_close_vnd": y_test_true,
        }
    )
    for model_name, arr in combined_test_preds.items():
        preds_df[f"pred_{model_name}"] = arr
    preds_df.to_csv(out_dir / "baseline_test_predictions.csv", index=False)
    preds_df.to_parquet(out_dir / "baseline_test_predictions.parquet", index=False, engine="pyarrow")

    # Persist trained ML models
    models_out_dir = out_dir / "saved_models"
    models_out_dir.mkdir(parents=True, exist_ok=True)
    for model_name, estimator in ml_res.best_models.items():
        joblib.dump(
            {
                "model_name": model_name,
                "backend": ml_res.model_backends[model_name],
                "window_size": ml_res.best_lookbacks[model_name],
                "estimator": estimator,
            },
            models_out_dir / f"{model_name.lower()}_L{ml_res.best_lookbacks[model_name]}.joblib",
        )

    # Generate diagnostic figures
    _plot_test_price_forecast(
        test_dates=test_raw["trade_date"],
        y_test_true=y_test_true,
        test_preds=combined_test_preds,
        out_path=out_dir / "baseline_test_price_forecast.png",
        dpi=dpi,
    )
    _plot_error_comparison(
        test_metrics_df=test_metrics_df,
        out_path=out_dir / "baseline_error_comparison.png",
        dpi=dpi,
    )
    _plot_lookback_sensitivity(
        lookback_grid_df=ml_res.lookback_grid_df,
        out_path=out_dir / "ml_lookback_sensitivity.png",
        dpi=dpi,
    )
    _plot_feature_importance(
        imp_df=ml_res.feature_importance_df,
        out_path=out_dir / "baseline_feature_importance_top15.png",
        dpi=dpi,
    )

    summary_payload = {
        "seed": seed,
        "train_rows": int(metadata["train_rows"]),
        "val_rows": int(metadata["val_rows"]),
        "test_rows": int(metadata["test_rows"]),
        "train_period": f"{metadata['train_start']} -> {metadata['train_end']}",
        "val_period": f"{metadata['val_start']} -> {metadata['val_end']}",
        "test_period": f"{metadata['test_start']} -> {metadata['test_end']}",
        "best_arima_order": list(stat_res.best_arima_order),
        "best_sarima_order": list(stat_res.best_sarima_order),
        "best_sarima_seasonal_order": list(stat_res.best_sarima_seasonal_order),
        "best_ml_lookbacks": ml_res.best_lookbacks,
        "ml_backends": ml_res.model_backends,
        "best_val_model": str(val_metrics_df.iloc[0]["model"]),
        "best_test_model": str(test_metrics_df.iloc[0]["model"]),
        "test_metrics": test_metrics_df.to_dict(orient="records"),
    }
    (out_dir / "baseline_summary.json").write_text(
        json.dumps(summary_payload, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    logger.info("Phase 3 Task T3.1 complete -> %s", out_dir)
    for row in test_metrics_df.to_dict(orient="records"):
        logger.info(
            "%-12s | RMSE=%7.2f | MAE=%7.2f | MAPE=%.3f%% | R2=%.4f | DA3=%.3f | F1=%.3f | MCC=%.3f | DM_p(vs ARIMA)=%.4f",
            row["model"],
            row["rmse"],
            row["mae"],
            row["mape"],
            row["r2"],
            row["da_3class"],
            row["f1_macro"],
            row["mcc"],
            row["dm_p_vs_arima"],
        )

    return summary_payload


def main() -> None:
    """CLI entrypoint for Task T3.1 baseline experiments."""
    parser = argparse.ArgumentParser(description="Run Task T3.1 Statistical & Classical ML Baselines.")
    parser.add_argument("--models-config", type=str, default="models_config.yaml")
    parser.add_argument("--features-config", type=str, default="features_config.yaml")
    args = parser.parse_args()

    run_phase3_baselines(
        models_config_path=args.models_config,
        features_config_path=args.features_config,
    )


if __name__ == "__main__":
    main()
