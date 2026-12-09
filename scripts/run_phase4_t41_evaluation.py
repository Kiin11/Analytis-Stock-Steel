"""Phase 4 Task T4.1: Statistical Evaluation (Regression, +/-0.5% Directional & DM Tests)."""

from __future__ import annotations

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

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.evaluation.metrics import build_model_evaluation_table, verify_vnd_price_scale
from src.evaluation.statistical_tests import (
    build_dm_comparison_table,
    diebold_mariano_test,
    pesaran_timmermann_test,
)
from src.utils.config import load_yaml_config, resolve_project_path
from src.utils.logger import get_logger

logger = get_logger(__name__)

ORDERED_MODEL_META: list[tuple[str, str, str]] = [
    ("Naive_RW", "Benchmark", "Naive_RW"),
    ("ARIMA", "EXP-01", "Baseline Statistical"),
    ("SARIMA", "EXP-02", "Baseline Statistical"),
    ("SVR", "EXP-03", "Baseline ML"),
    ("RandomForest", "EXP-04", "Baseline ML"),
    ("XGBoost", "EXP-05", "Baseline ML"),
    ("LSTM", "EXP-06", "Baseline Single DL"),
    ("BiLSTM", "EXP-07", "Baseline Single DL"),
    ("GRU", "EXP-08", "Baseline Single DL"),
    ("1D-CNN", "EXP-09", "Baseline Single DL"),
    ("Proposed_Full_WT", "EXP-10", "Proposed (WT)"),
    ("Proposed_Full_VMD", "EXP-11", "Proposed (VMD)"),
    ("Proposed_VMD_Residual", "EXP-12", "Proposed + Residual"),
    ("Ablation_wo_Attention", "EXP-13", "Ablation Study"),
    ("Ablation_wo_Spatial", "EXP-14", "Ablation Study"),
    ("Ablation_wo_Decomposition", "EXP-15", "Ablation Study"),
    ("Sensitivity_VMD_L20", "EXP-16", "Sensitivity Analysis"),
    ("Sensitivity_VMD_L60", "EXP-17", "Sensitivity Analysis"),
]


def _slugify(name: str) -> str:
    return name.lower().replace("-", "_").replace(" ", "_")


def load_all_test_predictions() -> tuple[pd.Series, np.ndarray, np.ndarray, dict[str, np.ndarray]]:
    """Load and verify aligned VND test-set forecasts from Phase 3 parquet files."""
    baselines_dir = resolve_project_path("experiments/baselines")
    proposed_dir = resolve_project_path("experiments/proposed")

    df_t31 = pd.read_parquet(baselines_dir / "baseline_test_predictions.parquet")
    df_t32 = pd.read_parquet(baselines_dir / "dl_single_test_predictions.parquet")
    df_t33 = pd.read_parquet(proposed_dir / "proposed_test_predictions.parquet")

    if not (
        np.array_equal(df_t31["trade_date"].to_numpy(), df_t32["trade_date"].to_numpy())
        and np.array_equal(df_t31["trade_date"].to_numpy(), df_t33["trade_date"].to_numpy())
    ):
        raise ValueError("Test trade_date alignment mismatch across Phase 3 prediction files.")

    dates = pd.to_datetime(df_t33["trade_date"])
    curr_close = df_t33["current_close_vnd"].to_numpy(dtype=np.float64)
    actual_next = df_t33["actual_next_close_vnd"].to_numpy(dtype=np.float64)
    verify_vnd_price_scale(curr_close, label="current_close_vnd")
    verify_vnd_price_scale(actual_next, label="actual_next_close_vnd")

    merged = pd.concat(
        [
            df_t31[[c for c in df_t31.columns if c.startswith("pred_")]],
            df_t32[[c for c in df_t32.columns if c.startswith("pred_")]],
            df_t33[[c for c in df_t33.columns if c.startswith("pred_")]],
        ],
        axis=1,
    )

    predictions: dict[str, np.ndarray] = {}
    for model_name, _, _ in ORDERED_MODEL_META:
        col = f"pred_{model_name}"
        if col not in merged.columns:
            raise KeyError(f"Missing expected prediction column '{col}' in Phase 3 artifacts.")
        arr = merged[col].to_numpy(dtype=np.float64)
        verify_vnd_price_scale(arr, label=col)
        predictions[model_name] = arr

    return dates, curr_close, actual_next, predictions


def _plot_dm_pvalue_heatmap(
    pairwise_p: pd.DataFrame,
    pairwise_stat: pd.DataFrame,
    out_path: Path,
    dpi: int = 300,
) -> Path:
    """Plot pairwise Harvey-Leybourne-Newbold DM test p-value heatmap (MSE loss)."""
    sns.set_theme(style="whitegrid", context="paper")
    fig, ax = plt.subplots(figsize=(13.5, 10.5))

    annot = pairwise_p.copy().astype(str)
    for r in pairwise_p.index:
        for c in pairwise_p.columns:
            if r == c:
                annot.loc[r, c] = "-"
            else:
                p_val = float(pairwise_p.loc[r, c])
                stat_val = float(pairwise_stat.loc[r, c])
                p_str = f"{p_val:.3f}" if p_val >= 0.001 else f"{p_val:.1e}"
                sig = "*" if p_val < 0.05 else ""
                annot.loc[r, c] = f"{stat_val:+.2f}\n({p_str}){sig}"

    mask = np.eye(len(pairwise_p), dtype=bool)
    sns.heatmap(
        pairwise_p.astype(float),
        mask=mask,
        annot=annot,
        fmt="",
        cmap="RdYlGn_r",
        vmin=0.0,
        vmax=0.15,
        linewidths=0.5,
        cbar_kws={"label": "Two-Sided DM Test p-value (* indicates p < 0.05)"},
        ax=ax,
        annot_kws={"size": 6.8},
    )
    ax.set_title(
        "Pairwise Diebold-Mariano (DM) Test: Row Model vs Column Benchmark (MSE Loss, h=1)",
        fontweight="bold",
        fontsize=12,
    )
    ax.tick_params(axis="x", rotation=35, labelsize=8.5)
    ax.tick_params(axis="y", rotation=0, labelsize=8.5)
    fig.tight_layout()
    fig.savefig(out_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    return out_path


def _plot_regression_and_directional_comparison(
    eval_df: pd.DataFrame,
    out_path: Path,
    dpi: int = 300,
) -> Path:
    """Plot 4-panel T4.1 comparison: RMSE, MAPE, DA (+/-0.5% & Binary), and F1/MCC."""
    sns.set_theme(style="whitegrid", context="paper")
    plot_df = eval_df[eval_df["model"] != "SVR"].copy()
    plot_df = plot_df.sort_values("rmse", ascending=True).reset_index(drop=True)

    fig, axes = plt.subplots(2, 2, figsize=(15.5, 10.5))

    # Panel 1: RMSE (VND)
    ax = axes[0, 0]
    colors = [
        "#d62728" if "Proposed" in m else ("#9467bd" if "Ablation" in m else "#1f77b4")
        for m in plot_df["model"]
    ]
    bars = ax.barh(plot_df["model"][::-1], plot_df["rmse"][::-1], color=colors[::-1], alpha=0.9)
    for bar in bars:
        w = float(bar.get_width())
        ax.text(w + 5.0, bar.get_y() + bar.get_height() / 2, f"{w:,.1f}", va="center", fontsize=7.5)
    ax.set_title("Test RMSE (VND) - SVR (6,150.6) Omitted for Scale", fontweight="bold")
    ax.set_xlabel("RMSE (VND)")
    ax.set_xlim(0, float(plot_df["rmse"].max()) * 1.16)

    # Panel 2: MAPE (%)
    ax = axes[0, 1]
    bars = ax.barh(plot_df["model"][::-1], plot_df["mape"][::-1], color=colors[::-1], alpha=0.9)
    for bar in bars:
        w = float(bar.get_width())
        ax.text(w + 0.03, bar.get_y() + bar.get_height() / 2, f"{w:.2f}%", va="center", fontsize=7.5)
    ax.set_title("Test MAPE (%) - Lower is Better", fontweight="bold")
    ax.set_xlabel("MAPE (%)")
    ax.set_xlim(0, float(plot_df["mape"].max()) * 1.16)

    # Panel 3: Directional Accuracy (3-class +/-0.5% & Binary)
    ax = axes[1, 0]
    y_pos = np.arange(len(plot_df))
    h_bar = 0.38
    ax.barh(
        y_pos + h_bar / 2,
        plot_df["da_binary"] * 100.0,
        height=h_bar,
        label="DA Binary (>0%)",
        color="#2ca02c",
        alpha=0.88,
    )
    ax.barh(
        y_pos - h_bar / 2,
        plot_df["da_3class"] * 100.0,
        height=h_bar,
        label="DA 3-Class (+/-0.5%)",
        color="#ff7f0e",
        alpha=0.88,
    )
    ax.set_yticks(y_pos)
    ax.set_yticklabels(plot_df["model"], fontsize=8)
    ax.invert_yaxis()
    ax.axvline(50.0, color="#444444", linestyle="--", linewidth=0.9)
    ax.set_title("Directional Accuracy (%): Binary vs +/-0.5% Threshold", fontweight="bold")
    ax.set_xlabel("Accuracy (%)")
    ax.legend(loc="lower right")

    # Panel 4: F1-Macro & MCC
    ax = axes[1, 1]
    ax.barh(
        y_pos + h_bar / 2,
        plot_df["f1_macro"],
        height=h_bar,
        label="F1-Macro (+/-0.5%)",
        color="#17becf",
        alpha=0.88,
    )
    ax.barh(
        y_pos - h_bar / 2,
        plot_df["mcc"],
        height=h_bar,
        label="MCC (+/-0.5%)",
        color="#bcbd22",
        alpha=0.88,
    )
    ax.set_yticks(y_pos)
    ax.set_yticklabels(plot_df["model"], fontsize=8)
    ax.invert_yaxis()
    ax.axvline(0.0, color="#444444", linestyle="--", linewidth=0.9)
    ax.set_title("3-Class Trend Quality: F1-Macro & MCC (+/-0.5%)", fontweight="bold")
    ax.set_xlabel("Score")
    ax.legend(loc="lower right")

    fig.suptitle(
        "Task T4.1: HPG Out-of-Sample Statistical Evaluation (All Metrics in VND)",
        fontsize=13.5,
        fontweight="bold",
    )
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(out_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    return out_path


def run_t41_evaluation() -> dict[str, Any]:
    """Execute Task T4.1 end-to-end and persist tables, .npy forecasts, and 300 DPI plots."""
    models_cfg = load_yaml_config("models_config.yaml")
    threshold = float(
        models_cfg.get("baselines", {}).get("evaluation", {}).get("direction_threshold", 0.005)
    )
    dpi = int(models_cfg.get("proposed_dual_branch", {}).get("figure_dpi", 300))

    eval_dir = resolve_project_path("experiments/evaluation")
    npy_dir = eval_dir / "predictions_npy"
    eval_dir.mkdir(parents=True, exist_ok=True)
    npy_dir.mkdir(parents=True, exist_ok=True)

    dates, curr_close, actual_next, predictions = load_all_test_predictions()

    np.save(npy_dir / "current_close_vnd.npy", curr_close)
    np.save(npy_dir / "actual_next_close_vnd.npy", actual_next)
    for model_name, pred_arr in predictions.items():
        np.save(npy_dir / f"pred_{_slugify(model_name)}.npy", pred_arr)

    eval_df = build_model_evaluation_table(
        predictions_dict=predictions,
        current_close_vnd=curr_close,
        y_true_vnd=actual_next,
        threshold=threshold,
    )

    meta_map = {m: (run_id, fam) for m, run_id, fam in ORDERED_MODEL_META}
    eval_df["run_id"] = eval_df["model"].map(lambda m: meta_map[m][0])
    eval_df["family"] = eval_df["model"].map(lambda m: meta_map[m][1])

    pt_rows: list[dict[str, Any]] = []
    for model_name in eval_df["model"]:
        pt = pesaran_timmermann_test(curr_close, actual_next, predictions[model_name], threshold=0.0)
        pt_rows.append(
            {
                "pt_stat": float(pt["pt_stat"]),
                "pt_p_value": float(pt["p_value"]),
                "pt_significant_05": bool(pt["significant_05"]),
            }
        )
    pt_df = pd.DataFrame(pt_rows)
    eval_df = pd.concat([eval_df, pt_df], axis=1)

    ref_models = ["Proposed_Full_VMD", "Proposed_Full_WT", "Proposed_VMD_Residual"]
    dm_vs_proposed_df = build_dm_comparison_table(
        y_true_vnd=actual_next,
        model_predictions=predictions,
        reference_models=ref_models,
        h=1,
    )

    # Attach two-sided DM p-value vs Proposed_Full_VMD and Proposed_Full_WT onto main table
    dm_vmd = dm_vs_proposed_df[dm_vs_proposed_df["reference_model"] == "Proposed_Full_VMD"].set_index(
        "candidate_model"
    )
    dm_wt = dm_vs_proposed_df[dm_vs_proposed_df["reference_model"] == "Proposed_Full_WT"].set_index(
        "candidate_model"
    )
    eval_df["dm_stat_vs_proposed_vmd"] = eval_df["model"].map(
        lambda m: float(dm_vmd.loc[m, "dm_stat_mse"])
    )
    eval_df["dm_p_vs_proposed_vmd"] = eval_df["model"].map(
        lambda m: float(dm_vmd.loc[m, "p_value_two_sided_mse"])
    )
    eval_df["dm_stat_vs_proposed_wt"] = eval_df["model"].map(
        lambda m: float(dm_wt.loc[m, "dm_stat_mse"])
    )
    eval_df["dm_p_vs_proposed_wt"] = eval_df["model"].map(
        lambda m: float(dm_wt.loc[m, "p_value_two_sided_mse"])
    )

    # Order columns cleanly
    col_order = [
        "run_id",
        "model",
        "family",
        "rmse",
        "mae",
        "mape",
        "r2",
        "da_3class",
        "da_binary",
        "f1_macro",
        "f1_weighted",
        "mcc",
        "pt_stat",
        "pt_p_value",
        "pt_significant_05",
        "dm_stat_vs_proposed_vmd",
        "dm_p_vs_proposed_vmd",
        "dm_stat_vs_proposed_wt",
        "dm_p_vs_proposed_wt",
        "pred_up_count",
        "pred_sideways_count",
        "pred_down_count",
    ]
    eval_df = eval_df[col_order]
    eval_df.to_csv(eval_dir / "t41_all_models_metrics_vnd.csv", index=False)
    dm_vs_proposed_df.to_csv(eval_dir / "t41_dm_test_vs_proposed.csv", index=False)

    # Build pairwise DM matrix across core models (excluding duplicate L=10 / residual aliases)
    matrix_models = [
        "Proposed_Full_WT",
        "Proposed_Full_VMD",
        "Ablation_wo_Attention",
        "Ablation_wo_Spatial",
        "Ablation_wo_Decomposition",
        "BiLSTM",
        "GRU",
        "1D-CNN",
        "LSTM",
        "ARIMA",
        "SARIMA",
        "Naive_RW",
        "RandomForest",
        "XGBoost",
        "SVR",
    ]
    p_mat = pd.DataFrame(index=matrix_models, columns=matrix_models, dtype=float)
    stat_mat = pd.DataFrame(index=matrix_models, columns=matrix_models, dtype=float)
    for m_row in matrix_models:
        for m_col in matrix_models:
            if m_row == m_col:
                p_mat.loc[m_row, m_col] = 1.0
                stat_mat.loc[m_row, m_col] = 0.0
            else:
                res = diebold_mariano_test(
                    actual_next, predictions[m_row], predictions[m_col], h=1, power=2
                )
                p_mat.loc[m_row, m_col] = float(res["p_value_two_sided"])
                stat_mat.loc[m_row, m_col] = float(res["dm_stat"])

    p_mat.to_csv(eval_dir / "t41_dm_pairwise_matrix_pvalues.csv")
    stat_mat.to_csv(eval_dir / "t41_dm_pairwise_matrix_stats.csv")

    _plot_dm_pvalue_heatmap(
        pairwise_p=p_mat,
        pairwise_stat=stat_mat,
        out_path=eval_dir / "t41_dm_pvalue_heatmap.png",
        dpi=dpi,
    )
    _plot_regression_and_directional_comparison(
        eval_df=eval_df,
        out_path=eval_dir / "t41_regression_directional_comparison.png",
        dpi=dpi,
    )

    sig_vmd = dm_vs_proposed_df[
        (dm_vs_proposed_df["reference_model"] == "Proposed_Full_VMD")
        & (dm_vs_proposed_df["significant_05_mse"])
        & (dm_vs_proposed_df["dm_stat_mse"] < 0)
    ]["candidate_model"].tolist()
    sig_wt = dm_vs_proposed_df[
        (dm_vs_proposed_df["reference_model"] == "Proposed_Full_WT")
        & (dm_vs_proposed_df["significant_05_mse"])
        & (dm_vs_proposed_df["dm_stat_mse"] < 0)
    ]["candidate_model"].tolist()

    summary = {
        "n_test_samples": int(len(actual_next)),
        "test_start_date": str(dates.iloc[0].date()),
        "test_end_date": str(dates.iloc[-1].date()),
        "direction_threshold": threshold,
        "vnd_price_verified": True,
        "n_npy_files_exported": int(len(predictions) + 2),
        "best_rmse_model": str(eval_df.iloc[0]["model"]),
        "best_rmse_vnd": float(eval_df.iloc[0]["rmse"]),
        "proposed_vmd_significantly_better_p05_vs": sig_vmd,
        "proposed_wt_significantly_better_p05_vs": sig_wt,
    }
    (eval_dir / "t41_evaluation_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    logger.info(
        "Task T4.1 complete: %d models evaluated in VND, DM p<0.05 (VMD better vs %s; WT better vs %s)",
        len(eval_df),
        sig_vmd,
        sig_wt,
    )
    return summary


def main() -> None:
    run_t41_evaluation()


if __name__ == "__main__":
    main()
