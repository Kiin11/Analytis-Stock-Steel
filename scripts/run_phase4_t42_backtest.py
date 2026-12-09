"""Phase 4 Task T4.2: Vietnam Market T+2.5 Trading Backtest Runner."""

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

from scripts.run_phase4_t41_evaluation import ORDERED_MODEL_META, load_all_test_predictions
from src.backtesting.performance import run_all_models_backtest
from src.utils.config import load_yaml_config, resolve_project_path
from src.utils.logger import get_logger

logger = get_logger(__name__)


def _plot_equity_and_drawdown(
    dates: pd.Series,
    sim_results: dict[str, Any],
    out_path: Path,
    dpi: int = 300,
) -> Path:
    """Plot Equity Curve (million VND) and Underwater Drawdown (%) vs Buy & Hold."""
    sns.set_theme(style="whitegrid", context="paper")
    dt = pd.to_datetime(dates)

    selected = [
        ("Buy_and_Hold", "Buy & Hold (HPG)", "#111111", "-", 2.1),
        ("Proposed_Full_VMD", "Proposed Full VMD (L=10)", "#d62728", "-", 2.0),
        ("Ablation_wo_Attention", "Ablation w/o Attention", "#9467bd", "--", 1.3),
        ("RandomForest", "Random Forest (L=20)", "#ff7f0e", "-.", 1.3),
        ("XGBoost", "XGBoost (XGBRegressor, L=10)", "#2ca02c", ":", 1.3),
        ("BiLSTM", "BiLSTM (L=20)", "#1f77b4", "--", 1.2),
    ]

    fig, axes = plt.subplots(
        2, 1, figsize=(14, 9), sharex=True, gridspec_kw={"height_ratios": [1.8, 1.0]}
    )

    for key, label, color, ls, lw in selected:
        if key not in sim_results:
            continue
        hist = sim_results[key].history
        axes[0].plot(
            dt,
            hist["equity_vnd"] / 1e6,
            label=label,
            color=color,
            linestyle=ls,
            linewidth=lw,
        )
        axes[1].plot(
            dt,
            hist["drawdown_pct"],
            label=label,
            color=color,
            linestyle=ls,
            linewidth=lw,
        )

    axes[0].axhline(100.0, color="#666666", linestyle=":", linewidth=0.9)
    axes[0].set_title(
        "Vietnam HOSE T+2.5 Backtest: Portfolio Equity Curve (Initial = 100M VND, Fees 0.15%/0.25%)",
        fontweight="bold",
    )
    axes[0].set_ylabel("Portfolio Equity (Million VND)")
    axes[0].legend(loc="upper left", ncol=3, frameon=True)

    axes[1].fill_between(
        dt,
        sim_results["Buy_and_Hold"].history["drawdown_pct"],
        0.0,
        color="#111111",
        alpha=0.10,
    )
    axes[1].set_title("Underwater Drawdown Curve (%)", fontweight="bold")
    axes[1].set_ylabel("Drawdown (%)")
    axes[1].set_xlabel("Test Trading Session Date")
    fig.autofmt_xdate(rotation=25)
    fig.tight_layout()
    fig.savefig(out_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    return out_path


def _plot_fee_sensitivity(
    std_df: pd.DataFrame,
    stress_df: pd.DataFrame,
    out_path: Path,
    dpi: int = 300,
) -> Path:
    """Compare Cumulative Return, Sharpe Ratio, and MDD across 0.15%/0.25% vs 0.30%/0.30% fees."""
    sns.set_theme(style="whitegrid", context="paper")
    focus_models = [
        "Buy & Hold (HPG)",
        "Proposed_Full_VMD",
        "Ablation_wo_Attention",
        "RandomForest",
        "XGBoost",
        "BiLSTM",
        "ARIMA",
    ]
    s1 = std_df[std_df["strategy"].isin(focus_models)].set_index("strategy").loc[focus_models]
    s2 = stress_df[stress_df["strategy"].isin(focus_models)].set_index("strategy").loc[focus_models]

    fig, axes = plt.subplots(1, 3, figsize=(16, 5.5))
    x = np.arange(len(focus_models))
    w = 0.38

    panels = [
        ("cumulative_return_pct", "Cumulative Return (%)", axes[0]),
        ("sharpe_ratio", "Annualized Sharpe Ratio (rf=3.5%)", axes[1]),
        ("max_drawdown_pct", "Maximum Drawdown (%)", axes[2]),
    ]
    for col, title, ax in panels:
        ax.bar(x - w / 2, s1[col], width=w, label="Standard (0.15% / 0.25%)", color="#1f77b4")
        ax.bar(x + w / 2, s2[col], width=w, label="Stress (0.30% / 0.30%)", color="#d62728")
        ax.set_title(title, fontweight="bold")
        ax.set_xticks(x)
        ax.set_xticklabels(focus_models, rotation=28, ha="right", fontsize=8.5)
        ax.axhline(0.0, color="#444444", linewidth=0.8)
        ax.legend(fontsize=8)

    fig.suptitle(
        "Task T4.2: Transaction Cost Sensitivity (Standard vs 0.30% Stress Fee Tier)",
        fontweight="bold",
        fontsize=13,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(out_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    return out_path


def run_t42_backtest() -> dict[str, Any]:
    """Execute Task T4.2 end-to-end and export tables, equity curves, and 300 DPI plots."""
    backtest_cfg = load_yaml_config("backtest_config.yaml")
    models_cfg = load_yaml_config("models_config.yaml")
    dpi = int(models_cfg.get("proposed_dual_branch", {}).get("figure_dpi", 300))

    bt_dir = resolve_project_path("experiments/backtesting")
    bt_dir.mkdir(parents=True, exist_ok=True)

    dates, curr_close, actual_next, predictions = load_all_test_predictions()

    # Standard Vietnam fee/tax: 0.15% buy, 0.25% sell
    std_df, std_sims = run_all_models_backtest(
        trade_dates=dates,
        current_close_vnd=curr_close,
        actual_next_close_vnd=actual_next,
        predictions_dict=predictions,
        backtest_cfg=backtest_cfg,
    )

    run_id_map = {"Buy & Hold (HPG)": "EXP-00"}
    for m_name, run_id, _ in ORDERED_MODEL_META:
        run_id_map[m_name] = run_id

    std_df.insert(0, "run_id", std_df["strategy"].map(lambda s: run_id_map.get(s, "N/A")))
    std_df.to_csv(bt_dir / "t42_backtest_metrics_all_models.csv", index=False)

    # Sensitivity fee/tax: 0.30% buy, 0.30% sell
    stress_df, _ = run_all_models_backtest(
        trade_dates=dates,
        current_close_vnd=curr_close,
        actual_next_close_vnd=actual_next,
        predictions_dict=predictions,
        backtest_cfg=backtest_cfg,
        buy_fee_rate=0.0030,
        sell_fee_tax_rate=0.0030,
    )
    stress_df.insert(0, "run_id", stress_df["strategy"].map(lambda s: run_id_map.get(s, "N/A")))

    # Sensitivity low-fee: 0.15% buy, 0.15% sell (excluding tax reference)
    low_df, _ = run_all_models_backtest(
        trade_dates=dates,
        current_close_vnd=curr_close,
        actual_next_close_vnd=actual_next,
        predictions_dict=predictions,
        backtest_cfg=backtest_cfg,
        buy_fee_rate=0.0015,
        sell_fee_tax_rate=0.0015,
    )
    low_df.insert(0, "run_id", low_df["strategy"].map(lambda s: run_id_map.get(s, "N/A")))

    std_df_tagged = std_df.assign(fee_tier="0.15% buy / 0.25% sell (Standard)")
    stress_df_tagged = stress_df.assign(fee_tier="0.30% buy / 0.30% sell (Stress)")
    low_df_tagged = low_df.assign(fee_tier="0.15% buy / 0.15% sell (Low)")
    sens_combined = pd.concat([low_df_tagged, std_df_tagged, stress_df_tagged], ignore_index=True)
    sens_combined.to_csv(bt_dir / "t42_fee_sensitivity_comparison.csv", index=False)

    # Save daily equity curves for key strategies
    eq_df = pd.DataFrame({"trade_date": pd.to_datetime(dates).dt.strftime("%Y-%m-%d")})
    for key, sim in std_sims.items():
        slug = key.lower().replace("-", "_").replace(" ", "_")
        eq_df[f"equity_{slug}"] = sim.history["equity_vnd"].to_numpy()
        eq_df[f"drawdown_{slug}"] = sim.history["drawdown_pct"].to_numpy()
    eq_df.to_csv(bt_dir / "t42_equity_curves_test.csv", index=False)
    eq_df.to_parquet(bt_dir / "t42_equity_curves_test.parquet", index=False, engine="pyarrow")

    # Save trade log for Proposed_Full_VMD
    vmd_sim = std_sims["Proposed_Full_VMD"]
    trade_rows = [vars(tr) for tr in vmd_sim.trades]
    pd.DataFrame(trade_rows).to_csv(bt_dir / "t42_trade_log_proposed_vmd.csv", index=False)
    vmd_sim.history.to_csv(bt_dir / "t42_daily_actions_proposed_vmd.csv", index=False)

    _plot_equity_and_drawdown(
        dates=dates,
        sim_results=std_sims,
        out_path=bt_dir / "t42_equity_and_drawdown_curve.png",
        dpi=dpi,
    )
    _plot_fee_sensitivity(
        std_df=std_df,
        stress_df=stress_df,
        out_path=bt_dir / "t42_fee_sensitivity_and_sharpe.png",
        dpi=dpi,
    )

    bh_row = std_df[std_df["strategy"] == "Buy & Hold (HPG)"].iloc[0].to_dict()
    vmd_row = std_df[std_df["strategy"] == "Proposed_Full_VMD"].iloc[0].to_dict()
    summary = {
        "test_start_date": str(pd.to_datetime(dates).iloc[0].date()),
        "test_end_date": str(pd.to_datetime(dates).iloc[-1].date()),
        "n_sessions": int(len(dates)),
        "buy_and_hold": bh_row,
        "proposed_full_vmd": vmd_row,
        "top_strategy_by_sharpe": std_df.sort_values("sharpe_ratio", ascending=False)
        .iloc[0][["run_id", "strategy", "cumulative_return_pct", "sharpe_ratio", "max_drawdown_pct"]]
        .to_dict(),
    }
    (bt_dir / "t42_backtest_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    logger.info(
        "Task T4.2 complete | Buy&Hold Ret=%.2f%% MDD=%.2f%% Sharpe=%.3f | Proposed_VMD Ret=%.2f%% MDD=%.2f%% Sharpe=%.3f Trades=%d T25_blocked=%d",
        bh_row["cumulative_return_pct"],
        bh_row["max_drawdown_pct"],
        bh_row["sharpe_ratio"],
        vmd_row["cumulative_return_pct"],
        vmd_row["max_drawdown_pct"],
        vmd_row["sharpe_ratio"],
        vmd_row["num_trades"],
        vmd_row["t25_blocked_sells"],
    )
    return summary


def main() -> None:
    run_t42_backtest()


if __name__ == "__main__":
    main()
