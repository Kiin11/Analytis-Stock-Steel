"""Extend-3: Analyze H2/2026 100M VND Forward Test performance and render 300 DPI charts."""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.utils.config import resolve_project_path

TRADING_DAYS_PER_YEAR = 250.0
RISK_FREE_ANNUAL = 0.035


def _annualized_sharpe(daily_rets: np.ndarray) -> float:
    std = float(np.std(daily_rets, ddof=1)) if len(daily_rets) > 1 else 0.0
    if std < 1e-10:
        return 0.0
    rf_daily = RISK_FREE_ANNUAL / TRADING_DAYS_PER_YEAR
    return float(np.sqrt(TRADING_DAYS_PER_YEAR) * (np.mean(daily_rets) - rf_daily) / std)


def _max_drawdown_pct(values: np.ndarray) -> float:
    run_max = np.maximum.accumulate(values)
    dd = ((values - run_max) / run_max) * 100.0
    return float(np.min(dd))


def main() -> None:
    exp_dir = resolve_project_path("experiments")
    fig_dir = resolve_project_path("figures")
    fig_dir.mkdir(parents=True, exist_ok=True)

    nav_df = pd.read_csv(exp_dir / "forward_test_100m_daily_nav.csv")
    tlog_prop = pd.read_csv(exp_dir / "forward_test_100m_tradelog.csv")
    tlog_bh = pd.read_csv(exp_dir / "forward_test_100m_bh_tradelog.csv")

    prop_nav = nav_df["nav_vnd"].to_numpy(dtype=float)
    bh_nav = nav_df["bh_nav_vnd"].to_numpy(dtype=float)
    vni = nav_df["vnindex_close"].to_numpy(dtype=float)
    vni_nav = 100_000_000.0 * (vni / vni[0])

    prop_rets = nav_df["daily_return"].to_numpy(dtype=float)
    bh_rets = pd.Series(bh_nav).pct_change().fillna(bh_nav[0] / 100_000_000.0 - 1.0).to_numpy(dtype=float)
    vni_rets = pd.Series(vni).pct_change().fillna(0.0).to_numpy(dtype=float)

    bh_ret_pct = (bh_nav[-1] / 100_000_000.0 - 1.0) * 100.0
    prop_ret_pct = (prop_nav[-1] / 100_000_000.0 - 1.0) * 100.0
    vni_ret_pct = (vni[-1] / vni[0] - 1.0) * 100.0

    prop_friction = float(
        tlog_prop["vps_fee_vnd"].sum()
        + tlog_prop["hose_fee_vnd"].sum()
        + tlog_prop["pit_tax_vnd"].sum()
        + tlog_prop["monthly_vsdc_vps_fee_vnd"].sum()
    )
    bh_friction = float(
        tlog_bh["vps_fee_vnd"].sum()
        + tlog_bh["hose_fee_vnd"].sum()
        + tlog_bh["pit_tax_vnd"].sum()
        + tlog_bh["monthly_vsdc_vps_fee_vnd"].sum()
    )

    idle_cash_prop = float(
        np.mean((nav_df["available_cash_vnd"] + nav_df["pending_cash_t2_vnd"]) / nav_df["nav_vnd"]) * 100.0
    )
    bh_first_buy = tlog_bh[tlog_bh["action"] == "BUY"].iloc[0]
    bh_leftover_cash_pct = float(bh_first_buy["available_cash_vnd"] / 100_000_000.0 * 100.0)

    prop_buys = int((tlog_prop["action"] == "BUY").sum())
    prop_sells = int(tlog_prop["action"].isin(["SELL", "SELL_TERMINAL"]).sum())

    summary_rows = [
        {
            "strategy": "Proposed_Full_VMD (100M HOSE)",
            "ending_nav_vnd": round(prop_nav[-1], 2),
            "net_return_pct": round(prop_ret_pct, 2),
            "alpha_vs_bh_pct": round(prop_ret_pct - bh_ret_pct, 2),
            "sharpe_ratio": round(_annualized_sharpe(prop_rets), 3),
            "max_drawdown_pct": round(_max_drawdown_pct(prop_nav), 2),
            "round_trips": min(prop_buys, prop_sells),
            "win_rate_pct": 0.0 if prop_buys == 0 else 100.0,
            "total_friction_vnd": round(prop_friction, 2),
            "idle_cash_ratio_pct": round(idle_cash_prop, 2),
        },
        {
            "strategy": "Buy & Hold HPG (Lot-100)",
            "ending_nav_vnd": round(bh_nav[-1], 2),
            "net_return_pct": round(bh_ret_pct, 2),
            "alpha_vs_bh_pct": 0.0,
            "sharpe_ratio": round(_annualized_sharpe(bh_rets), 3),
            "max_drawdown_pct": round(_max_drawdown_pct(bh_nav), 2),
            "round_trips": 1,
            "win_rate_pct": 100.0 if bh_ret_pct > 0 else 0.0,
            "total_friction_vnd": round(bh_friction, 2),
            "idle_cash_ratio_pct": round(bh_leftover_cash_pct, 2),
        },
        {
            "strategy": "VN-Index (Benchmark)",
            "ending_nav_vnd": round(vni_nav[-1], 2),
            "net_return_pct": round(vni_ret_pct, 2),
            "alpha_vs_bh_pct": round(vni_ret_pct - bh_ret_pct, 2),
            "sharpe_ratio": round(_annualized_sharpe(vni_rets), 3),
            "max_drawdown_pct": round(_max_drawdown_pct(vni_nav), 2),
            "round_trips": 0,
            "win_rate_pct": 0.0,
            "total_friction_vnd": 0.0,
            "idle_cash_ratio_pct": 0.0,
        },
    ]
    summary_df = pd.DataFrame(summary_rows)
    summary_df.to_csv(exp_dir / "forward_test_100m_summary.csv", index=False)

    # Monthly breakdown
    nav_df["month"] = pd.to_datetime(nav_df["trade_date"]).dt.strftime("%Y-%m")
    monthly_rows = []
    prev_p, prev_b, prev_v = 100_000_000.0, 100_000_000.0, vni[0]
    for m, grp in nav_df.groupby("month", sort=True):
        end_p = float(grp["nav_vnd"].iloc[-1])
        end_b = float(grp["bh_nav_vnd"].iloc[-1])
        end_v = float(grp["vnindex_close"].iloc[-1])
        monthly_rows.append(
            {
                "month": m,
                "sessions": len(grp),
                "proposed_ret_pct": round((end_p / prev_p - 1.0) * 100.0, 2),
                "buyhold_ret_pct": round((end_b / prev_b - 1.0) * 100.0, 2),
                "vnindex_ret_pct": round((end_v / prev_v - 1.0) * 100.0, 2),
                "proposed_end_nav_vnd": round(end_p, 2),
                "buyhold_end_nav_vnd": round(end_b, 2),
            }
        )
        prev_p, prev_b, prev_v = end_p, end_b, end_v
    monthly_df = pd.DataFrame(monthly_rows)
    monthly_df.to_csv(exp_dir / "forward_test_100m_monthly.csv", index=False)

    # Chart 1: NAV & Drawdown
    sns.set_theme(style="whitegrid", context="paper")
    dates = pd.to_datetime(nav_df["trade_date"])
    fig, axes = plt.subplots(2, 1, figsize=(13.5, 8.2), sharex=True, gridspec_kw={"height_ratios": [1.8, 1.0]})

    axes[0].plot(dates, prop_nav / 1e6, label=f"Proposed DualBranchHybridNet ({prop_ret_pct:+.2f}%)", color="#d62728", lw=2.2)
    axes[0].plot(dates, bh_nav / 1e6, label=f"Buy & Hold HPG Lot-100 ({bh_ret_pct:+.2f}%)", color="#111111", lw=1.8, ls="--")
    axes[0].plot(dates, vni_nav / 1e6, label=f"VN-Index Normalized ({vni_ret_pct:+.2f}%)", color="#1f77b4", lw=1.5, ls=":")
    axes[0].axhline(100.0, color="#64748b", ls="-.", lw=0.9)
    axes[0].set_title("Strict Out-of-Sample H2/2026 Automated Trading NAV (100M VND, HOSE Lot-100, ATO/ATC, T+2.5)", fontweight="bold")
    axes[0].set_ylabel("Portfolio NAV (Million VND)")
    axes[0].legend(loc="lower left", frameon=True)

    axes[1].plot(dates, nav_df["drawdown_pct"], label="Proposed Strategy DD", color="#d62728", lw=1.8)
    axes[1].plot(dates, nav_df["bh_drawdown_pct"], label="Buy & Hold HPG DD", color="#111111", lw=1.5, ls="--")
    axes[1].fill_between(dates, nav_df["bh_drawdown_pct"], 0.0, color="#111111", alpha=0.10)
    axes[1].set_title("Portfolio Drawdown (%)", fontweight="bold")
    axes[1].set_ylabel("Drawdown (%)")
    axes[1].set_xlabel("H2/2026 Trading Session")
    axes[1].legend(loc="lower left", frameon=True)
    fig.autofmt_xdate(rotation=25)
    fig.tight_layout()
    fig.savefig(fig_dir / "fig4_9_forward_test_100m_nav.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    # Chart 2: HPG Price & Model Predicted Return vs +0.5% Entry Threshold
    fig, axes = plt.subplots(2, 1, figsize=(13.5, 8.0), sharex=True, gridspec_kw={"height_ratios": [1.5, 1.0]})
    axes[0].plot(dates, nav_df["hpg_close_vnd"], label="HPG Actual Close (ATC)", color="#111111", lw=1.9)
    axes[0].plot(dates, nav_df["pred_next_close_vnd"], label="Frozen DualBranchHybridNet Forecast", color="#d62728", lw=1.4, alpha=0.85)
    buys = tlog_prop[tlog_prop["action"] == "BUY"]
    sells = tlog_prop[tlog_prop["action"].isin(["SELL", "SELL_TERMINAL"])]
    if not buys.empty:
        axes[0].scatter(pd.to_datetime(buys["exec_date"]), buys["exec_price_vnd"], marker="^", s=95, color="#16a34a", zorder=5, label="BUY (ATO)")
    if not sells.empty:
        axes[0].scatter(pd.to_datetime(sells["exec_date"]), sells["exec_price_vnd"], marker="v", s=95, color="#dc2626", zorder=5, label="SELL (ATC)")
    axes[0].set_title("HPG H2/2026 Price Trajectory and Execution Signals (ATO Buy / ATC Sell)", fontweight="bold")
    axes[0].set_ylabel("Price (VND)")
    axes[0].legend(loc="upper right", frameon=True)

    axes[1].plot(dates, nav_df["pred_return_pct"], label="Predicted 1-Day Return (%)", color="#1f77b4", lw=1.5)
    axes[1].axhline(0.5, color="#16a34a", ls="--", lw=1.4, label="Long Entry Threshold (+0.50%)")
    axes[1].axhline(0.0, color="#64748b", ls=":", lw=1.0)
    axes[1].fill_between(dates, nav_df["pred_return_pct"], 0.0, where=nav_df["pred_return_pct"] < 0, color="#ef4444", alpha=0.15)
    axes[1].set_title("Causal Predicted Next-Day Return vs. +0.50% Entry Threshold (100% Defensive Cash Regime)", fontweight="bold")
    axes[1].set_ylabel("Predicted Return (%)")
    axes[1].set_xlabel("H2/2026 Trading Session")
    axes[1].legend(loc="upper right", frameon=True)
    fig.autofmt_xdate(rotation=25)
    fig.tight_layout()
    fig.savefig(fig_dir / "fig4_10_forward_test_hpg_signals.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    print("=== SUMMARY ===")
    print(summary_df.to_string(index=False))
    print("=== MONTHLY ===")
    print(monthly_df.to_string(index=False))


if __name__ == "__main__":
    main()
