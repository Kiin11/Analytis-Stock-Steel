"""Vietnam market trading backtest engine (T+2.5 settlement, fees/tax, crisis analysis)."""

from src.backtesting.performance import (
    compute_portfolio_metrics,
    run_all_models_backtest,
)
from src.backtesting.strategy import (
    BacktestSimulationResult,
    TradeRecord,
    simulate_buy_and_hold,
    simulate_vietnam_t25_strategy,
)

__all__ = [
    "BacktestSimulationResult",
    "TradeRecord",
    "compute_portfolio_metrics",
    "run_all_models_backtest",
    "simulate_buy_and_hold",
    "simulate_vietnam_t25_strategy",
]
