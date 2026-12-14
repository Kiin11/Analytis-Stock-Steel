"""Unit tests for HOSE 100M VND simulator (Extend-1)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.backtesting.live_sim_100m import (
    BUY_FEE_RATE,
    LOT_SIZE,
    SELL_FEE_TAX_RATE,
    VPS_SYSTEM_FEE_MONTH,
    VSDC_DEPOSITORY_PER_SHARE_MONTH,
    simulate_hose_100m_portfolio,
    simulate_hose_buy_and_hold_100m,
)


def _synthetic_hose_df(n: int = 8) -> pd.DataFrame:
    dates = pd.bdate_range("2026-07-01", periods=n)
    return pd.DataFrame(
        {
            "trade_date": dates,
            "hpg_open": np.full(n, 25_000.0),
            "hpg_high": np.full(n, 25_600.0),
            "hpg_low": np.full(n, 24_800.0),
            "hpg_close": np.full(n, 25_500.0),
        }
    )


def test_lot100_ato_buy_t25_lock_t2_cash_and_fees() -> None:
    df = _synthetic_hose_df(8)
    # Day 0: buy signal (+1%), Day 1: sell signal (-1% -> MUST BE BLOCKED by T+2.5),
    # Day 2: sell signal (-1% -> T+2 afternoon ATC ALLOWED), Day 3: buy signal (+1% -> BLOCKED until T+2 cash on Day 4)
    preds = np.array([0.01, -0.01, -0.01, 0.01, 0.0, 0.0, 0.0, 0.0])
    sig_dates = ["2026-06-30"] + [d.strftime("%Y-%m-%d") for d in df["trade_date"].iloc[:-1]]

    res = simulate_hose_100m_portfolio(df, preds, sig_dates, liquidate_at_end=False)
    tlog = res.trade_log

    buys = tlog[tlog["action"] == "BUY"]
    sells = tlog[tlog["action"] == "SELL"]
    assert len(buys) == 1
    assert len(sells) == 1

    # Lot-100 check: floor(100,000,000 / (100 * 25,000 * 1.00177)) = 39 lots = 3,900 shares
    b = buys.iloc[0]
    assert b["lots"] == 39
    assert b["shares"] == 3900
    assert b["shares"] % LOT_SIZE == 0
    assert b["session_window"] == "ATO"
    assert b["exec_price_vnd"] == pytest.approx(25_000.0)
    assert (b["vps_fee_vnd"] + b["hose_fee_vnd"]) == pytest.approx(3900 * 25_000.0 * BUY_FEE_RATE, rel=1e-4)

    # T+2.5 check: sell on Day 1 was blocked, executed at Day 2 ATC
    assert res.t25_blocked_sells == 1
    s = sells.iloc[0]
    assert s["exec_date"] == df["trade_date"].iloc[2].strftime("%Y-%m-%d")
    assert s["session_window"] == "ATC"
    assert s["shares"] == 3900
    assert (s["vps_fee_vnd"] + s["hose_fee_vnd"] + s["pit_tax_vnd"]) == pytest.approx(
        3900 * 25_500.0 * SELL_FEE_TAX_RATE, rel=1e-4
    )

    # T+2 cash check: cash proceeds from Day 2 ATC remain pending on Day 3 and settle on Day 4
    nav = res.daily_nav
    assert nav.loc[2, "pending_cash_t2_vnd"] > 0.0
    assert nav.loc[3, "pending_cash_t2_vnd"] > 0.0
    assert nav.loc[4, "pending_cash_t2_vnd"] == 0.0

    # Monthly fee check at month end (Day 7)
    assert nav.loc[7, "monthly_fee_vnd"] == pytest.approx(VPS_SYSTEM_FEE_MONTH, rel=1e-4)


def test_buy_and_hold_accounting_identity() -> None:
    df = _synthetic_hose_df(6)
    bh = simulate_hose_buy_and_hold_100m(df)
    nav = bh.daily_nav
    # Check daily accounting identity before final liquidation
    for idx in range(len(nav) - 1):
        row = nav.iloc[idx]
        expected_nav = row["available_cash_vnd"] + row["pending_cash_t2_vnd"] + row["total_shares"] * row["hpg_close_vnd"]
        assert row["nav_vnd"] == pytest.approx(expected_nav, abs=1e-2)
    expected_vsdc = 3900 * VSDC_DEPOSITORY_PER_SHARE_MONTH + VPS_SYSTEM_FEE_MONTH
    assert nav.iloc[-1]["monthly_fee_vnd"] == pytest.approx(expected_vsdc, rel=1e-3)
