"""Portfolio performance metrics and multi-model Vietnam backtest runner."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from src.backtesting.strategy import (
    BacktestSimulationResult,
    simulate_buy_and_hold,
    simulate_vietnam_t25_strategy,
)


def compute_portfolio_metrics(
    sim_result: BacktestSimulationResult,
    trading_days_per_year: int = 250,
    risk_free_rate_annual: float = 0.035,
) -> dict[str, float | int | str]:
    """Compute Cumulative Return, Annualized Sharpe Ratio (250d, rf=3.5%), and MDD.

    Args:
        sim_result: Completed :class:`BacktestSimulationResult`.
        trading_days_per_year: Annualization factor (default ``250`` per Vietnam HOSE).
        risk_free_rate_annual: Annual Vietnam risk-free rate (default ``0.035`` = 3.5%).

    Returns:
        Dictionary of financial performance and trade execution metrics.
    """
    hist = sim_result.history
    equity = hist["equity_vnd"].to_numpy(dtype=np.float64)
    daily_ret = hist["strategy_return"].to_numpy(dtype=np.float64)
    n_days = len(equity)

    if n_days == 0:
        return {
            "strategy": sim_result.strategy_name,
            "cumulative_return_pct": 0.0,
            "annualized_return_pct": 0.0,
            "annualized_volatility_pct": 0.0,
            "sharpe_ratio": 0.0,
            "max_drawdown_pct": 0.0,
            "calmar_ratio": 0.0,
            "win_rate_pct": 0.0,
            "profit_factor": 0.0,
            "num_buys": 0,
            "num_sells": 0,
            "num_trades": 0,
            "exposure_pct": 0.0,
            "t25_blocked_sells": 0,
            "total_fees_paid_vnd": 0.0,
            "final_equity_vnd": sim_result.initial_capital,
        }

    cum_ret = (equity[-1] / sim_result.initial_capital) - 1.0
    years = max(n_days / float(trading_days_per_year), 1.0 / float(trading_days_per_year))
    ann_ret = (1.0 + cum_ret) ** (1.0 / years) - 1.0 if cum_ret > -1.0 else -1.0

    daily_std = float(np.std(daily_ret, ddof=0))
    ann_vol = daily_std * np.sqrt(float(trading_days_per_year))

    rf_daily = risk_free_rate_annual / float(trading_days_per_year)
    excess_mean = float(np.mean(daily_ret - rf_daily))
    sharpe = (
        float((excess_mean / daily_std) * np.sqrt(float(trading_days_per_year)))
        if daily_std > 1e-12
        else 0.0
    )

    equity_with_start = np.concatenate([[sim_result.initial_capital], equity])
    running_max = np.maximum.accumulate(equity_with_start)
    drawdowns = (equity_with_start - running_max) / running_max
    max_dd = float(np.min(drawdowns))

    calmar = float(ann_ret / abs(max_dd)) if abs(max_dd) > 1e-12 else 0.0

    trade_rets = [tr.net_return_pct for tr in sim_result.trades]
    if trade_rets:
        wins = [r for r in trade_rets if r > 0.0]
        losses = [abs(r) for r in trade_rets if r < 0.0]
        win_rate_pct = (len(wins) / len(trade_rets)) * 100.0
        profit_factor = (sum(wins) / sum(losses)) if sum(losses) > 1e-12 else (99.0 if wins else 0.0)
    else:
        win_rate_pct = 0.0
        profit_factor = 0.0

    exposure_pct = float(
        (hist["action"].isin(["BUY", "HOLD_LONG", "HOLD_LOCKED_T25"])).mean() * 100.0
    )

    return {
        "strategy": sim_result.strategy_name,
        "cumulative_return_pct": round(cum_ret * 100.0, 2),
        "annualized_return_pct": round(ann_ret * 100.0, 2),
        "annualized_volatility_pct": round(ann_vol * 100.0, 2),
        "sharpe_ratio": round(sharpe, 3),
        "max_drawdown_pct": round(max_dd * 100.0, 2),
        "calmar_ratio": round(calmar, 3),
        "win_rate_pct": round(win_rate_pct, 2),
        "profit_factor": round(float(profit_factor), 3),
        "num_buys": int(sim_result.num_buys),
        "num_sells": int(sim_result.num_sells),
        "num_trades": int(sim_result.num_trades),
        "exposure_pct": round(exposure_pct, 2),
        "t25_blocked_sells": int(sim_result.t25_blocked_sells),
        "total_fees_paid_vnd": round(sim_result.total_fees_paid_vnd, 2),
        "final_equity_vnd": round(sim_result.final_equity_vnd, 2),
    }


def run_all_models_backtest(
    trade_dates: pd.Series | np.ndarray,
    current_close_vnd: np.ndarray,
    actual_next_close_vnd: np.ndarray,
    predictions_dict: dict[str, np.ndarray],
    backtest_cfg: dict[str, Any],
    buy_fee_rate: float | None = None,
    sell_fee_tax_rate: float | None = None,
    exit_threshold: float | None = None,
) -> tuple[pd.DataFrame, dict[str, BacktestSimulationResult]]:
    """Run Vietnam T+2.5 backtest across Buy & Hold and all candidate models."""
    sig_cfg = backtest_cfg["signal"]
    exe_cfg = backtest_cfg["execution"]
    eval_cfg = backtest_cfg["evaluation"]

    initial_capital = float(exe_cfg["initial_capital"])
    buy_fee = float(exe_cfg["buy_fee_rate"] if buy_fee_rate is None else buy_fee_rate)
    sell_fee = float(exe_cfg["sell_fee_tax_rate"] if sell_fee_tax_rate is None else sell_fee_tax_rate)
    settlement = int(exe_cfg["settlement_cycle_sessions"])
    entry_thr = float(sig_cfg["return_threshold"])
    exit_thr = float(sig_cfg["close_threshold"] if exit_threshold is None else exit_threshold)
    td_year = int(eval_cfg["trading_days_per_year"])
    rf_annual = float(eval_cfg["risk_free_rate_annual"])

    results: dict[str, BacktestSimulationResult] = {}
    rows: list[dict[str, Any]] = []

    bh_res = simulate_buy_and_hold(
        trade_dates=trade_dates,
        current_close_vnd=current_close_vnd,
        actual_next_close_vnd=actual_next_close_vnd,
        initial_capital=initial_capital,
        buy_fee_rate=buy_fee,
        sell_fee_tax_rate=sell_fee,
        liquidate_at_end=True,
    )
    bh_metrics = compute_portfolio_metrics(
        bh_res, trading_days_per_year=td_year, risk_free_rate_annual=rf_annual
    )
    bh_ret_pct = float(bh_metrics["cumulative_return_pct"])
    results["Buy_and_Hold"] = bh_res
    rows.append(
        {
            **bh_metrics,
            "buyhold_return_pct": bh_ret_pct,
            "excess_return_vs_bh_pct": 0.0,
            "buy_fee_rate": buy_fee,
            "sell_fee_tax_rate": sell_fee,
        }
    )

    for model_name, pred_arr in predictions_dict.items():
        sim = simulate_vietnam_t25_strategy(
            trade_dates=trade_dates,
            current_close_vnd=current_close_vnd,
            actual_next_close_vnd=actual_next_close_vnd,
            predicted_next_close_vnd=pred_arr,
            strategy_name=model_name,
            initial_capital=initial_capital,
            buy_fee_rate=buy_fee,
            sell_fee_tax_rate=sell_fee,
            entry_threshold=entry_thr,
            exit_threshold=exit_thr,
            settlement_sessions=settlement,
            liquidate_at_end=True,
        )
        m = compute_portfolio_metrics(
            sim, trading_days_per_year=td_year, risk_free_rate_annual=rf_annual
        )
        results[model_name] = sim
        rows.append(
            {
                **m,
                "buyhold_return_pct": bh_ret_pct,
                "excess_return_vs_bh_pct": round(float(m["cumulative_return_pct"]) - bh_ret_pct, 2),
                "buy_fee_rate": buy_fee,
                "sell_fee_tax_rate": sell_fee,
            }
        )

    return pd.DataFrame(rows), results
