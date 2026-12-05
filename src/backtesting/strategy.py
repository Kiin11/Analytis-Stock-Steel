"""Vietnam stock market trading strategy simulator enforcing T+2.5 settlement and fees/tax."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass
class TradeRecord:
    """Single completed or open trade cycle record."""

    entry_date: str
    exit_date: str
    entry_price_vnd: float
    exit_price_vnd: float
    sessions_held: int
    gross_return_pct: float
    net_return_pct: float
    buy_fee_vnd: float
    sell_fee_vnd: float
    closed_by_terminal: bool


@dataclass
class BacktestSimulationResult:
    """Daily equity curve, trade logs, and execution diagnostics for a strategy."""

    strategy_name: str
    history: pd.DataFrame
    trades: list[TradeRecord]
    initial_capital: float
    final_equity_vnd: float
    buy_fee_rate: float
    sell_fee_tax_rate: float
    settlement_sessions: int
    num_buys: int
    num_sells: int
    num_trades: int
    t25_blocked_sells: int
    total_fees_paid_vnd: float


def simulate_vietnam_t25_strategy(
    trade_dates: pd.Series | np.ndarray | list[str],
    current_close_vnd: np.ndarray,
    actual_next_close_vnd: np.ndarray,
    predicted_next_close_vnd: np.ndarray,
    strategy_name: str = "Strategy",
    initial_capital: float = 100_000_000.0,
    buy_fee_rate: float = 0.0015,
    sell_fee_tax_rate: float = 0.0025,
    entry_threshold: float = 0.005,
    exit_threshold: float = 0.0,
    settlement_sessions: int = 3,
    liquidate_at_end: bool = True,
) -> BacktestSimulationResult:
    """Simulate a Long/Cash strategy on HOSE with T+2.5 settlement and realistic fees.

    Args:
        trade_dates: Sequence of anchor session dates ``t``.
        current_close_vnd: 1D array of anchor closing prices ``P_t`` in VND.
        actual_next_close_vnd: 1D array of actual next-session prices ``P_{t+1}`` in VND.
        predicted_next_close_vnd: 1D array of predicted next-session prices ``P_hat_{t+1}``.
        strategy_name: Identifier for the strategy.
        initial_capital: Starting cash in VND (default ``100,000,000``).
        buy_fee_rate: Brokerage fee fraction deducted on buy (default ``0.0015`` = 0.15%).
        sell_fee_tax_rate: Brokerage fee + PIT deducted on sell (default ``0.0025`` = 0.25%).
        entry_threshold: Minimum predicted return to open Long (default ``0.005`` = +0.5%).
        exit_threshold: Predicted return below which a Sell signal triggers (default ``0.0``).
        settlement_sessions: Minimum trading sessions held before selling is permitted
            under Vietnam's T+2.5 cycle (default ``3``).
        liquidate_at_end: Whether to deduct exit fee/tax if holding at the final session.

    Returns:
        :class:`BacktestSimulationResult` containing daily equity curve and trade records.
    """
    dates = pd.to_datetime(pd.Series(trade_dates)).dt.strftime("%Y-%m-%d").to_numpy()
    curr = np.asarray(current_close_vnd, dtype=np.float64).ravel()
    actual = np.asarray(actual_next_close_vnd, dtype=np.float64).ravel()
    pred = np.asarray(predicted_next_close_vnd, dtype=np.float64).ravel()

    n = len(curr)
    if not (len(dates) == len(actual) == len(pred) == n):
        raise ValueError("Input arrays must all have identical length.")
    if n == 0:
        raise ValueError("Input arrays must not be empty.")
    if settlement_sessions < 1:
        raise ValueError(f"settlement_sessions must be >= 1, got {settlement_sessions}.")

    safe_curr = np.where(np.abs(curr) < 1e-8, 1e-8, curr)
    pred_returns = (pred - curr) / safe_curr
    actual_returns = (actual - curr) / safe_curr

    cash = float(initial_capital)
    position_value = 0.0
    in_position = False
    sessions_held = 0

    entry_date = ""
    entry_price = 0.0
    entry_equity_before_fee = 0.0
    entry_buy_fee = 0.0

    num_buys = 0
    num_sells = 0
    blocked_sells = 0
    total_fees_paid = 0.0

    history_rows: list[dict[str, float | int | str | bool]] = []
    trades: list[TradeRecord] = []

    prev_equity = float(initial_capital)

    for t in range(n):
        pred_ret = float(pred_returns[t])
        act_ret = float(actual_returns[t])
        action = "HOLD_CASH"
        t25_blocked = False
        fee_this_step = 0.0

        if not in_position:
            if pred_ret > entry_threshold:
                buy_fee = cash * buy_fee_rate
                invested = cash - buy_fee
                total_fees_paid += buy_fee
                fee_this_step += buy_fee
                num_buys += 1

                entry_date = str(dates[t])
                entry_price = float(curr[t])
                entry_equity_before_fee = cash
                entry_buy_fee = buy_fee

                cash = 0.0
                position_value = invested * (1.0 + act_ret)
                in_position = True
                sessions_held = 1
                action = "BUY"
            else:
                position_value = 0.0
                sessions_held = 0
                action = "HOLD_CASH"
        else:
            if pred_ret < exit_threshold:
                if sessions_held >= settlement_sessions:
                    sell_fee = position_value * sell_fee_tax_rate
                    proceeds = position_value - sell_fee
                    total_fees_paid += sell_fee
                    fee_this_step += sell_fee
                    num_sells += 1

                    gross_ret_pct = (float(curr[t]) / entry_price - 1.0) * 100.0
                    net_ret_pct = (proceeds / entry_equity_before_fee - 1.0) * 100.0
                    trades.append(
                        TradeRecord(
                            entry_date=entry_date,
                            exit_date=str(dates[t]),
                            entry_price_vnd=entry_price,
                            exit_price_vnd=float(curr[t]),
                            sessions_held=sessions_held,
                            gross_return_pct=gross_ret_pct,
                            net_return_pct=net_ret_pct,
                            buy_fee_vnd=entry_buy_fee,
                            sell_fee_vnd=sell_fee,
                            closed_by_terminal=False,
                        )
                    )

                    cash = proceeds
                    position_value = 0.0
                    in_position = False
                    sessions_held = 0
                    action = "SELL"
                else:
                    blocked_sells += 1
                    t25_blocked = True
                    position_value = position_value * (1.0 + act_ret)
                    sessions_held += 1
                    action = "HOLD_LOCKED_T25"
            else:
                position_value = position_value * (1.0 + act_ret)
                sessions_held += 1
                action = "HOLD_LONG"

        # Terminal mark-to-market liquidation on the final session
        if t == n - 1 and in_position and liquidate_at_end:
            sell_fee = position_value * sell_fee_tax_rate
            proceeds = position_value - sell_fee
            total_fees_paid += sell_fee
            fee_this_step += sell_fee

            gross_ret_pct = (float(actual[t]) / entry_price - 1.0) * 100.0
            net_ret_pct = (proceeds / entry_equity_before_fee - 1.0) * 100.0
            trades.append(
                TradeRecord(
                    entry_date=entry_date,
                    exit_date=str(dates[t]),
                    entry_price_vnd=entry_price,
                    exit_price_vnd=float(actual[t]),
                    sessions_held=sessions_held,
                    gross_return_pct=gross_ret_pct,
                    net_return_pct=net_ret_pct,
                    buy_fee_vnd=entry_buy_fee,
                    sell_fee_vnd=sell_fee,
                    closed_by_terminal=True,
                )
            )
            cash = proceeds
            position_value = 0.0
            in_position = False

        equity_end = cash if not in_position else position_value
        step_ret = (equity_end / prev_equity) - 1.0
        prev_equity = equity_end

        history_rows.append(
            {
                "trade_date": str(dates[t]),
                "current_close_vnd": float(curr[t]),
                "actual_next_close_vnd": float(actual[t]),
                "predicted_next_close_vnd": float(pred[t]),
                "pred_return": pred_ret,
                "actual_return": act_ret,
                "action": action,
                "in_position": 1 if in_position else 0,
                "sessions_held": int(sessions_held),
                "t25_blocked_sell": bool(t25_blocked),
                "fee_paid_vnd": fee_this_step,
                "equity_vnd": equity_end,
                "strategy_return": step_ret,
            }
        )

    history_df = pd.DataFrame(history_rows)
    running_max = history_df["equity_vnd"].cummax()
    history_df["drawdown_pct"] = ((history_df["equity_vnd"] - running_max) / running_max) * 100.0

    return BacktestSimulationResult(
        strategy_name=strategy_name,
        history=history_df,
        trades=trades,
        initial_capital=float(initial_capital),
        final_equity_vnd=float(history_df["equity_vnd"].iloc[-1]),
        buy_fee_rate=float(buy_fee_rate),
        sell_fee_tax_rate=float(sell_fee_tax_rate),
        settlement_sessions=int(settlement_sessions),
        num_buys=num_buys,
        num_sells=num_sells,
        num_trades=num_buys + num_sells,
        t25_blocked_sells=blocked_sells,
        total_fees_paid_vnd=total_fees_paid,
    )


def simulate_buy_and_hold(
    trade_dates: pd.Series | np.ndarray | list[str],
    current_close_vnd: np.ndarray,
    actual_next_close_vnd: np.ndarray,
    initial_capital: float = 100_000_000.0,
    buy_fee_rate: float = 0.0015,
    sell_fee_tax_rate: float = 0.0025,
    liquidate_at_end: bool = True,
) -> BacktestSimulationResult:
    """Simulate a Buy & Hold benchmark on HPG over the exact same test sessions."""
    curr = np.asarray(current_close_vnd, dtype=np.float64).ravel()
    # Force an entry on t=0 (> +0.5%) and hold continuously through the end.
    synthetic_pred = curr * 1.02
    return simulate_vietnam_t25_strategy(
        trade_dates=trade_dates,
        current_close_vnd=curr,
        actual_next_close_vnd=actual_next_close_vnd,
        predicted_next_close_vnd=synthetic_pred,
        strategy_name="Buy & Hold (HPG)",
        initial_capital=initial_capital,
        buy_fee_rate=buy_fee_rate,
        sell_fee_tax_rate=sell_fee_tax_rate,
        entry_threshold=0.005,
        exit_threshold=-1.0,
        settlement_sessions=1,
        liquidate_at_end=liquidate_at_end,
    )
