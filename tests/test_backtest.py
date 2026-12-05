"""Mandatory unit tests for Task T4.2 Vietnam T+2.5 backtesting engine."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.backtesting.performance import compute_portfolio_metrics
from src.backtesting.strategy import simulate_buy_and_hold, simulate_vietnam_t25_strategy


def test_t25_settlement_blocks_early_sell() -> None:
    """Verify stock bought at t=0 cannot be sold at T+1 or T+2, only at T+3."""
    dates = pd.date_range("2025-04-01", periods=6, freq="B")
    curr = np.array([20000.0, 20200.0, 19800.0, 19600.0, 19200.0, 19000.0])
    actual_next = np.array([20200.0, 19800.0, 19600.0, 19200.0, 19000.0, 19100.0])
    # Buy at t=0 (+1.0% > +0.5%), then predict drop at t=1, t=2, t=3, t=4
    pred_next = np.array([20200.0, 19796.0, 19404.0, 19208.0, 18816.0, 18900.0])

    sim = simulate_vietnam_t25_strategy(
        trade_dates=dates,
        current_close_vnd=curr,
        actual_next_close_vnd=actual_next,
        predicted_next_close_vnd=pred_next,
        initial_capital=100_000_000.0,
        buy_fee_rate=0.0015,
        sell_fee_tax_rate=0.0025,
        entry_threshold=0.005,
        exit_threshold=0.0,
        settlement_sessions=3,
    )

    actions = sim.history["action"].tolist()
    assert actions[0] == "BUY"
    assert actions[1] == "HOLD_LOCKED_T25"
    assert actions[2] == "HOLD_LOCKED_T25"
    assert actions[3] == "SELL"
    assert actions[4] == "HOLD_CASH"
    assert sim.t25_blocked_sells == 2
    assert sim.num_buys == 1
    assert sim.num_sells == 1
    assert sim.trades[0].sessions_held == 3


def test_transaction_fees_and_tax_deducted_accurately() -> None:
    """Verify exact 0.15% buy fee and 0.25% sell fee+tax deduction and 0.30% stress."""
    dates = pd.date_range("2025-05-01", periods=5, freq="B")
    curr = np.full(5, 20000.0)
    actual_next = np.full(5, 20000.0)  # Flat price -> pure fee impact
    pred_next = np.array([20200.0, 20050.0, 20050.0, 19800.0, 20000.0])

    sim_std = simulate_vietnam_t25_strategy(
        trade_dates=dates,
        current_close_vnd=curr,
        actual_next_close_vnd=actual_next,
        predicted_next_close_vnd=pred_next,
        initial_capital=100_000_000.0,
        buy_fee_rate=0.0015,
        sell_fee_tax_rate=0.0025,
        entry_threshold=0.005,
        exit_threshold=0.0,
        settlement_sessions=3,
    )
    expected_final = 100_000_000.0 * (1.0 - 0.0015) * (1.0 - 0.0025)
    assert sim_std.final_equity_vnd == pytest.approx(expected_final, rel=1e-9)

    sim_high_fee = simulate_vietnam_t25_strategy(
        trade_dates=dates,
        current_close_vnd=curr,
        actual_next_close_vnd=actual_next,
        predicted_next_close_vnd=pred_next,
        initial_capital=100_000_000.0,
        buy_fee_rate=0.0030,
        sell_fee_tax_rate=0.0030,
        entry_threshold=0.005,
        exit_threshold=0.0,
        settlement_sessions=3,
    )
    assert sim_high_fee.final_equity_vnd < sim_std.final_equity_vnd


def test_performance_metrics_mdd_sharpe_and_buy_hold() -> None:
    """Verify Cumulative Return, Sharpe Ratio (250d, rf=3.5%), and MDD on Buy & Hold."""
    dates = pd.date_range("2025-06-01", periods=4, freq="B")
    curr = np.array([20000.0, 22000.0, 19800.0, 21780.0])
    actual_next = np.array([22000.0, 19800.0, 21780.0, 21780.0])

    bh = simulate_buy_and_hold(
        trade_dates=dates,
        current_close_vnd=curr,
        actual_next_close_vnd=actual_next,
        initial_capital=100_000_000.0,
        buy_fee_rate=0.0015,
        sell_fee_tax_rate=0.0025,
    )
    metrics = compute_portfolio_metrics(bh, trading_days_per_year=250, risk_free_rate_annual=0.035)

    # Gross return 20000 -> 21780 is +8.9%, minus 0.15% buy and 0.25% sell
    expected_cum_pct = ((1.0 - 0.0015) * (21780.0 / 20000.0) * (1.0 - 0.0025) - 1.0) * 100.0
    assert metrics["cumulative_return_pct"] == pytest.approx(expected_cum_pct, abs=0.02)
    assert metrics["max_drawdown_pct"] <= -9.9  # 22000 -> 19800 is -10% drawdown
    assert np.isfinite(metrics["sharpe_ratio"])
    assert metrics["num_buys"] == 1
