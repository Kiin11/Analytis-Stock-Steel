"""HOSE 100M VND realistic portfolio simulator (lot-100, ATO/ATC, T+2.5 shares, T+2 cash, VPS fees)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

LOT_SIZE = 100
VPS_BROKERAGE_RATE = 0.0015
HOSE_EXCHANGE_RATE = 0.00027
PIT_SELL_TAX_RATE = 0.0010
BUY_FEE_RATE = VPS_BROKERAGE_RATE + HOSE_EXCHANGE_RATE  # 0.177%
SELL_FEE_TAX_RATE = VPS_BROKERAGE_RATE + HOSE_EXCHANGE_RATE + PIT_SELL_TAX_RATE  # 0.277%
VSDC_DEPOSITORY_PER_SHARE_MONTH = 0.27
VPS_SYSTEM_FEE_MONTH = 27_500.0


@dataclass
class LiveSim100MResult:
    """Container for daily ledger and trade execution log of the 100M VND simulator."""

    strategy_name: str
    daily_nav: pd.DataFrame
    trade_log: pd.DataFrame
    initial_capital_vnd: float
    ending_nav_vnd: float
    net_return_pct: float
    total_fees_vnd: float
    num_buys: int
    num_sells: int
    num_round_trips: int
    t25_blocked_sells: int


def _is_ceiling_locked(open_p: float, high_p: float, low_p: float, prev_close: float) -> bool:
    """Detect HOSE +7% ceiling-locked opening (no seller liquidity at ATO)."""
    if prev_close <= 0:
        return False
    return open_p >= prev_close * 1.068 and abs(high_p - low_p) < 1e-6 and abs(open_p - high_p) < 1e-6


def _is_floor_locked(close_p: float, high_p: float, low_p: float, prev_close: float) -> bool:
    """Detect HOSE -7% floor-locked closing (no buyer liquidity at ATC)."""
    if prev_close <= 0:
        return False
    return close_p <= prev_close * 0.932 and abs(high_p - low_p) < 1e-6 and abs(close_p - low_p) < 1e-6


def simulate_hose_100m_portfolio(
    session_df: pd.DataFrame,
    pred_returns: np.ndarray,
    signal_dates: list[str] | np.ndarray,
    strategy_name: str = "DualBranchHybridNet_VMD",
    initial_capital_vnd: float = 100_000_000.0,
    entry_threshold: float = 0.005,
    exit_threshold: float = 0.0,
    liquidate_at_end: bool = True,
) -> LiveSim100MResult:
    """Simulate automated HOSE 100M VND trading obeying lot-100, ATO/ATC, T+2.5, T+2, and VPS fees.

    Args:
        session_df: DataFrame with columns ``trade_date``, ``hpg_open``, ``hpg_high``,
            ``hpg_low``, ``hpg_close`` ordered chronologically for the simulation horizon.
        pred_returns: Predicted 1-step return ``(P_hat_t - P_{t-1}) / P_{t-1}`` known at
            close of ``t-1`` before session ``t`` opens.
        signal_dates: Date string ``t-1`` when each prediction signal was generated.
        strategy_name: Strategy identifier.
        initial_capital_vnd: Starting cash (default 100,000,000 VND).
        entry_threshold: Long entry threshold (default +0.5% = 0.005).
        exit_threshold: Exit threshold (default 0.0%).
        liquidate_at_end: Whether to realize terminal ATC sell fee/tax on final session if holding.
    """
    n = len(session_df)
    if n == 0 or len(pred_returns) != n or len(signal_dates) != n:
        raise ValueError("session_df, pred_returns, and signal_dates must have equal non-zero length.")

    dates = pd.to_datetime(session_df["trade_date"]).dt.strftime("%Y-%m-%d").to_numpy()
    months = pd.to_datetime(session_df["trade_date"]).dt.to_period("M").to_numpy()
    opens = session_df["hpg_open"].to_numpy(dtype=float)
    highs = session_df["hpg_high"].to_numpy(dtype=float)
    lows = session_df["hpg_low"].to_numpy(dtype=float)
    closes = session_df["hpg_close"].to_numpy(dtype=float)

    available_cash = float(initial_capital_vnd)
    pending_cash_queue: list[tuple[int, float]] = []  # (settle_session_idx, amount_vnd)
    available_shares = 0
    pending_share_queue: list[tuple[int, int]] = []  # (settle_session_idx, shares)

    total_fees_vnd = 0.0
    num_buys = 0
    num_sells = 0
    blocked_sells = 0

    trade_rows: list[dict[str, object]] = []
    nav_rows: list[dict[str, object]] = []

    for i in range(n):
        # 1. Settle T+2 cash at start of session i (available for ATO buy)
        still_pending_cash: list[tuple[int, float]] = []
        for settle_i, amt in pending_cash_queue:
            if i >= settle_i:
                available_cash += amt
            else:
                still_pending_cash.append((settle_i, amt))
        pending_cash_queue = still_pending_cash

        # 2. Settle T+2.5 shares by afternoon of T+2 (available for ATC sell on session >= buy_i + 2)
        still_pending_shares: list[tuple[int, int]] = []
        for settle_i, qty in pending_share_queue:
            if i >= settle_i:
                available_shares += qty
            else:
                still_pending_shares.append((settle_i, qty))
        pending_share_queue = still_pending_shares

        sig_dt = str(signal_dates[i])
        exec_dt = str(dates[i])
        pred_ret = float(pred_returns[i])
        open_p = float(opens[i])
        high_p = float(highs[i])
        low_p = float(lows[i])
        close_p = float(closes[i])
        prev_c = float(closes[i - 1]) if i > 0 else open_p

        pending_cash_t2 = sum(amt for _, amt in pending_cash_queue)
        pending_shares_t25 = sum(qty for _, qty in pending_share_queue)

        # 3. BUY check at ATO (lot-100 strictly)
        if pred_ret > entry_threshold and available_cash >= LOT_SIZE * open_p * (1.0 + BUY_FEE_RATE):
            if not _is_ceiling_locked(open_p, high_p, low_p, prev_c):
                max_lots = int(available_cash // (LOT_SIZE * open_p * (1.0 + BUY_FEE_RATE)))
                if max_lots >= 1:
                    buy_shares = max_lots * LOT_SIZE
                    gross_val = buy_shares * open_p
                    vps_fee = gross_val * VPS_BROKERAGE_RATE
                    hose_fee = gross_val * HOSE_EXCHANGE_RATE
                    total_buy_fee = vps_fee + hose_fee
                    total_cost = gross_val + total_buy_fee

                    available_cash -= total_cost
                    total_fees_vnd += total_buy_fee
                    num_buys += 1
                    pending_share_queue.append((i + 2, buy_shares))

                    pending_cash_t2 = sum(amt for _, amt in pending_cash_queue)
                    pending_shares_t25 = sum(qty for _, qty in pending_share_queue)
                    total_shares = available_shares + pending_shares_t25
                    nav_now = available_cash + pending_cash_t2 + total_shares * close_p

                    trade_rows.append(
                        {
                            "signal_date": sig_dt,
                            "exec_date": exec_dt,
                            "session_window": "ATO",
                            "action": "BUY",
                            "pred_return_pct": round(pred_ret * 100.0, 4),
                            "exec_price_vnd": round(open_p, 2),
                            "lots": max_lots,
                            "shares": buy_shares,
                            "gross_value_vnd": round(gross_val, 2),
                            "vps_fee_vnd": round(vps_fee, 2),
                            "hose_fee_vnd": round(hose_fee, 2),
                            "pit_tax_vnd": 0.0,
                            "monthly_vsdc_vps_fee_vnd": 0.0,
                            "available_cash_vnd": round(available_cash, 2),
                            "pending_cash_t2_vnd": round(pending_cash_t2, 2),
                            "available_shares": available_shares,
                            "pending_shares_t25": pending_shares_t25,
                            "nav_end_vnd": round(nav_now, 2),
                        }
                    )

        # 4. SELL check at ATC (T+2.5 available shares only, lot-100)
        total_shares_before_sell = available_shares + sum(q for _, q in pending_share_queue)
        if pred_ret < exit_threshold and total_shares_before_sell > 0:
            if available_shares == 0:
                blocked_sells += 1
            elif not _is_floor_locked(close_p, high_p, low_p, prev_c):
                sell_shares = (available_shares // LOT_SIZE) * LOT_SIZE
                if sell_shares >= LOT_SIZE:
                    sell_lots = sell_shares // LOT_SIZE
                    gross_val = sell_shares * close_p
                    vps_fee = gross_val * VPS_BROKERAGE_RATE
                    hose_fee = gross_val * HOSE_EXCHANGE_RATE
                    pit_tax = gross_val * PIT_SELL_TAX_RATE
                    total_sell_cost = vps_fee + hose_fee + pit_tax
                    net_proceeds = gross_val - total_sell_cost

                    available_shares -= sell_shares
                    total_fees_vnd += total_sell_cost
                    num_sells += 1
                    pending_cash_queue.append((i + 2, net_proceeds))

                    pending_cash_t2 = sum(amt for _, amt in pending_cash_queue)
                    pending_shares_t25 = sum(qty for _, qty in pending_share_queue)
                    total_shares = available_shares + pending_shares_t25
                    nav_now = available_cash + pending_cash_t2 + total_shares * close_p

                    trade_rows.append(
                        {
                            "signal_date": sig_dt,
                            "exec_date": exec_dt,
                            "session_window": "ATC",
                            "action": "SELL",
                            "pred_return_pct": round(pred_ret * 100.0, 4),
                            "exec_price_vnd": round(close_p, 2),
                            "lots": sell_lots,
                            "shares": sell_shares,
                            "gross_value_vnd": round(gross_val, 2),
                            "vps_fee_vnd": round(vps_fee, 2),
                            "hose_fee_vnd": round(hose_fee, 2),
                            "pit_tax_vnd": round(pit_tax, 2),
                            "monthly_vsdc_vps_fee_vnd": 0.0,
                            "available_cash_vnd": round(available_cash, 2),
                            "pending_cash_t2_vnd": round(pending_cash_t2, 2),
                            "available_shares": available_shares,
                            "pending_shares_t25": pending_shares_t25,
                            "nav_end_vnd": round(nav_now, 2),
                        }
                    )

        # 5. Deduct monthly VSDC depository + VPS system fee on last session of each month
        monthly_fee_today = 0.0
        is_month_end = (i == n - 1) or (months[i] != months[i + 1])
        total_shares_now = available_shares + sum(qty for _, qty in pending_share_queue)
        if is_month_end:
            vsdc_fee = total_shares_now * VSDC_DEPOSITORY_PER_SHARE_MONTH
            monthly_fee_today = vsdc_fee + VPS_SYSTEM_FEE_MONTH
            available_cash -= monthly_fee_today
            total_fees_vnd += monthly_fee_today

        # 6. Terminal liquidation at ATC on final session if requested and shares remain
        if i == n - 1 and liquidate_at_end and total_shares_now > 0:
            # Settle any T+2.5 shares for end-of-horizon valuation or liquidate available shares
            gross_val = total_shares_now * close_p
            vps_fee = gross_val * VPS_BROKERAGE_RATE
            hose_fee = gross_val * HOSE_EXCHANGE_RATE
            pit_tax = gross_val * PIT_SELL_TAX_RATE
            total_sell_cost = vps_fee + hose_fee + pit_tax
            net_proceeds = gross_val - total_sell_cost

            available_cash += net_proceeds
            total_fees_vnd += total_sell_cost
            available_shares = 0
            pending_share_queue.clear()
            num_sells += 1
            trade_rows.append(
                {
                    "signal_date": sig_dt,
                    "exec_date": exec_dt,
                    "session_window": "ATC",
                    "action": "SELL_TERMINAL",
                    "pred_return_pct": round(pred_ret * 100.0, 4),
                    "exec_price_vnd": round(close_p, 2),
                    "lots": total_shares_now // LOT_SIZE,
                    "shares": total_shares_now,
                    "gross_value_vnd": round(gross_val, 2),
                    "vps_fee_vnd": round(vps_fee, 2),
                    "hose_fee_vnd": round(hose_fee, 2),
                    "pit_tax_vnd": round(pit_tax, 2),
                    "monthly_vsdc_vps_fee_vnd": round(monthly_fee_today, 2),
                    "available_cash_vnd": round(available_cash, 2),
                    "pending_cash_t2_vnd": round(sum(amt for _, amt in pending_cash_queue), 2),
                    "available_shares": 0,
                    "pending_shares_t25": 0,
                    "nav_end_vnd": round(available_cash + sum(amt for _, amt in pending_cash_queue), 2),
                }
            )
        elif is_month_end:
            # Record monthly fee entry on trade log for full auditability
            pending_cash_t2 = sum(amt for _, amt in pending_cash_queue)
            pending_shares_t25 = sum(qty for _, qty in pending_share_queue)
            nav_eod = available_cash + pending_cash_t2 + (available_shares + pending_shares_t25) * close_p
            trade_rows.append(
                {
                    "signal_date": exec_dt,
                    "exec_date": exec_dt,
                    "session_window": "EOD",
                    "action": "MONTHLY_FEE",
                    "pred_return_pct": round(pred_ret * 100.0, 4),
                    "exec_price_vnd": round(close_p, 2),
                    "lots": 0,
                    "shares": 0,
                    "gross_value_vnd": 0.0,
                    "vps_fee_vnd": 0.0,
                    "hose_fee_vnd": 0.0,
                    "pit_tax_vnd": 0.0,
                    "monthly_vsdc_vps_fee_vnd": round(monthly_fee_today, 2),
                    "available_cash_vnd": round(available_cash, 2),
                    "pending_cash_t2_vnd": round(pending_cash_t2, 2),
                    "available_shares": available_shares,
                    "pending_shares_t25": pending_shares_t25,
                    "nav_end_vnd": round(nav_eod, 2),
                }
            )

        # Daily accounting balance
        pending_cash_t2 = sum(amt for _, amt in pending_cash_queue)
        pending_shares_t25 = sum(qty for _, qty in pending_share_queue)
        total_shares_eod = available_shares + pending_shares_t25
        stock_val_eod = total_shares_eod * close_p
        nav_eod = available_cash + pending_cash_t2 + stock_val_eod

        nav_rows.append(
            {
                "trade_date": exec_dt,
                "hpg_open_vnd": open_p,
                "hpg_close_vnd": close_p,
                "pred_return_pct": pred_ret * 100.0,
                "available_cash_vnd": available_cash,
                "pending_cash_t2_vnd": pending_cash_t2,
                "available_shares": available_shares,
                "pending_shares_t25": pending_shares_t25,
                "total_shares": total_shares_eod,
                "stock_value_vnd": stock_val_eod,
                "monthly_fee_vnd": monthly_fee_today,
                "nav_vnd": nav_eod,
            }
        )

    nav_df = pd.DataFrame(nav_rows)
    nav_df["daily_return"] = nav_df["nav_vnd"].pct_change().fillna(
        (nav_df["nav_vnd"].iloc[0] / initial_capital_vnd) - 1.0
    )
    running_max = nav_df["nav_vnd"].cummax()
    nav_df["drawdown_pct"] = ((nav_df["nav_vnd"] - running_max) / running_max) * 100.0

    # Settle any remaining pending T+2 cash in final ending_nav_vnd check
    ending_nav = float(nav_df["nav_vnd"].iloc[-1])
    net_ret_pct = (ending_nav / initial_capital_vnd - 1.0) * 100.0

    return LiveSim100MResult(
        strategy_name=strategy_name,
        daily_nav=nav_df,
        trade_log=pd.DataFrame(trade_rows),
        initial_capital_vnd=float(initial_capital_vnd),
        ending_nav_vnd=ending_nav,
        net_return_pct=net_ret_pct,
        total_fees_vnd=float(total_fees_vnd),
        num_buys=num_buys,
        num_sells=num_sells,
        num_round_trips=min(num_buys, num_sells),
        t25_blocked_sells=blocked_sells,
    )


def simulate_hose_buy_and_hold_100m(
    session_df: pd.DataFrame,
    initial_capital_vnd: float = 100_000_000.0,
) -> LiveSim100MResult:
    """Simulate Buy & Hold HPG with 100M VND buying max lot-100 at ATO on day 0 and selling ATC at end."""
    n = len(session_df)
    dates = pd.to_datetime(session_df["trade_date"]).dt.strftime("%Y-%m-%d").to_numpy()
    pred_rets = np.zeros(n, dtype=float)
    pred_rets[0] = 0.02  # Force buy max lots at ATO on first session
    return simulate_hose_100m_portfolio(
        session_df=session_df,
        pred_returns=pred_rets,
        signal_dates=dates,
        strategy_name="Buy & Hold (HPG Lot-100)",
        initial_capital_vnd=initial_capital_vnd,
        entry_threshold=0.005,
        exit_threshold=-1.0,
        liquidate_at_end=True,
    )
