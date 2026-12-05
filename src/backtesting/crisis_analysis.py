"""Zero-leakage Steel Cycle Crisis Stress Test (2021 Peak & 2022 Crash + 2025 Shock)."""

from __future__ import annotations

import copy
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from sklearn.preprocessing import MinMaxScaler

from src.backtesting.performance import compute_portfolio_metrics
from src.backtesting.strategy import simulate_buy_and_hold, simulate_vietnam_t25_strategy
from src.evaluation.metrics import evaluate_hpg_forecast
from src.evaluation.statistical_tests import diebold_mariano_test
from src.features.decomposition import decompose_window_vmd
from src.features.splitter import (
    TARGET_NEXT_CLOSE,
    attach_supervised_targets,
    inverse_transform_target,
)
from src.features.technical_indicators import get_hpg_model_feature_columns
from src.models.baselines.dl_single import build_sequence_sliding_windows
from src.models.proposed.dual_branch_net import (
    DualBranchDataset,
    DualBranchHybridNet,
    _append_causal_velocity,
    train_dual_branch_model,
)
from src.utils.config import load_yaml_config, resolve_project_path
from src.utils.logger import get_logger
from src.utils.seed import set_global_seed

logger = get_logger(__name__)


@dataclass
class CrisisStressTestResult:
    """Artifacts and metrics from zero-leakage 2021-2022 Steel Cycle Crisis evaluation."""

    crisis_model: DualBranchHybridNet
    scaler_X_crisis: MinMaxScaler
    scaler_y_crisis: MinMaxScaler
    feature_names: list[str]
    window_size: int
    crisis_ds: DualBranchDataset
    crisis_predictions_df: pd.DataFrame
    crisis_combined_metrics: dict[str, Any]
    subperiods_df: pd.DataFrame
    crisis_temporal_weights: np.ndarray
    crisis_branch_weights: np.ndarray
    train_end_date: str
    val_end_date: str
    elapsed_sec: float


def _build_causal_vmd_windows(
    close_series_scaled: np.ndarray,
    start_indices: np.ndarray,
    window_size: int,
    k_modes: int,
    alpha: float,
    tau: float,
    dc: int,
    init: int,
    tol: float,
    include_velocity: bool,
) -> np.ndarray:
    """Run causal sliding-window VMD strictly over past window [t - L + 1, t]."""
    n_samples = len(start_indices)
    out = np.empty((n_samples, window_size, k_modes), dtype=np.float32)
    for idx, t in enumerate(start_indices):
        win = close_series_scaled[t - window_size + 1 : t + 1]
        out[idx] = decompose_window_vmd(
            win,
            k_modes=k_modes,
            alpha=alpha,
            tau=tau,
            dc=dc,
            init=init,
            tol=tol,
        ).astype(np.float32)
    if include_velocity:
        out = _append_causal_velocity(out)
    return out


def _evaluate_period_slice(
    period_name: str,
    df_slice: pd.DataFrame,
    backtest_cfg: dict[str, Any],
    threshold: float,
) -> dict[str, Any]:
    """Compute forecast metrics + Vietnam T+2.5 backtest vs Buy & Hold on a slice."""
    dates = df_slice["trade_date"]
    curr = df_slice["current_close_vnd"].to_numpy(dtype=np.float64)
    actual = df_slice["actual_next_close_vnd"].to_numpy(dtype=np.float64)
    pred = df_slice["pred_proposed_vmd"].to_numpy(dtype=np.float64)

    fc = evaluate_hpg_forecast(curr, actual, pred, threshold=threshold)
    dm_naive = diebold_mariano_test(actual, pred, curr, h=1, power=2)

    sig_cfg = backtest_cfg["signal"]
    exe_cfg = backtest_cfg["execution"]
    eval_cfg = backtest_cfg["evaluation"]

    sim_strat = simulate_vietnam_t25_strategy(
        trade_dates=dates,
        current_close_vnd=curr,
        actual_next_close_vnd=actual,
        predicted_next_close_vnd=pred,
        strategy_name=f"Proposed_VMD_{period_name}",
        initial_capital=float(exe_cfg["initial_capital"]),
        buy_fee_rate=float(exe_cfg["buy_fee_rate"]),
        sell_fee_tax_rate=float(exe_cfg["sell_fee_tax_rate"]),
        entry_threshold=float(sig_cfg["return_threshold"]),
        exit_threshold=float(sig_cfg["close_threshold"]),
        settlement_sessions=int(exe_cfg["settlement_cycle_sessions"]),
        liquidate_at_end=True,
    )
    sim_bh = simulate_buy_and_hold(
        trade_dates=dates,
        current_close_vnd=curr,
        actual_next_close_vnd=actual,
        initial_capital=float(exe_cfg["initial_capital"]),
        buy_fee_rate=float(exe_cfg["buy_fee_rate"]),
        sell_fee_tax_rate=float(exe_cfg["sell_fee_tax_rate"]),
        liquidate_at_end=True,
    )

    m_strat = compute_portfolio_metrics(
        sim_strat,
        trading_days_per_year=int(eval_cfg["trading_days_per_year"]),
        risk_free_rate_annual=float(eval_cfg["risk_free_rate_annual"]),
    )
    m_bh = compute_portfolio_metrics(
        sim_bh,
        trading_days_per_year=int(eval_cfg["trading_days_per_year"]),
        risk_free_rate_annual=float(eval_cfg["risk_free_rate_annual"]),
    )

    return {
        "period": period_name,
        "start_date": str(pd.to_datetime(dates).iloc[0].date()),
        "end_date": str(pd.to_datetime(dates).iloc[-1].date()),
        "n_sessions": int(len(df_slice)),
        "rmse": float(fc["rmse"]),
        "mae": float(fc["mae"]),
        "mape": float(fc["mape"]),
        "r2": float(fc["r2"]),
        "da_3class": float(fc["da_3class"]),
        "da_binary": float(fc["da_binary"]),
        "f1_macro": float(fc["f1_macro"]),
        "mcc": float(fc["mcc"]),
        "dm_stat_vs_naive": float(dm_naive["dm_stat"]),
        "dm_p_vs_naive": float(dm_naive["p_value_two_sided"]),
        "cum_return_pct": float(m_strat["cumulative_return_pct"]),
        "sharpe_ratio": float(m_strat["sharpe_ratio"]),
        "max_drawdown_pct": float(m_strat["max_drawdown_pct"]),
        "exposure_pct": float(m_strat["exposure_pct"]),
        "num_trades": int(m_strat["num_trades"]),
        "t25_blocked_sells": int(m_strat["t25_blocked_sells"]),
        "buyhold_return_pct": float(m_bh["cumulative_return_pct"]),
        "buyhold_sharpe": float(m_bh["sharpe_ratio"]),
        "buyhold_mdd_pct": float(m_bh["max_drawdown_pct"]),
        "excess_return_vs_bh_pct": round(
            float(m_strat["cumulative_return_pct"]) - float(m_bh["cumulative_return_pct"]), 2
        ),
        "mdd_improvement_pct": round(
            float(m_strat["max_drawdown_pct"]) - float(m_bh["max_drawdown_pct"]), 2
        ),
        "sim_strategy": sim_strat,
        "sim_buy_hold": sim_bh,
    }


def run_crisis_stress_test(
    features_path: str | Path = "data/processed/features.parquet",
    best_hyperparams_path: str | Path = "configs/best_hyperparams.yaml",
    models_config_path: str | Path = "models_config.yaml",
    backtest_config_path: str | Path = "backtest_config.yaml",
    crisis_start: str = "2021-09-01",
    crisis_end: str = "2022-12-31",
    seed: int = 42,
) -> CrisisStressTestResult:
    """Train Proposed_Full_VMD strictly pre-crisis (< 2021-09-01) and stress-test 2021-2022."""
    set_global_seed(seed)

    feat_df = pd.read_parquet(resolve_project_path(features_path))
    best_hp = load_yaml_config(best_hyperparams_path)
    models_cfg = load_yaml_config(models_config_path)
    backtest_cfg = load_yaml_config(backtest_config_path)

    proposed_cfg = copy.deepcopy(best_hp["proposed_dual_branch"])
    vmd_cfg = models_cfg["decomposition"]["vmd"]
    win_len = int(proposed_cfg.get("default_lookback", 10))
    include_vel = bool(proposed_cfg.get("include_decomp_velocity", True))
    threshold = float(backtest_cfg["signal"]["return_threshold"])

    supervised = attach_supervised_targets(
        feat_df, price_col="hpg_close", horizon=1, direction_threshold=threshold
    )
    feature_names = get_hpg_model_feature_columns(supervised)

    c_start_ts = pd.Timestamp(crisis_start)
    c_end_ts = pd.Timestamp(crisis_end)

    pre_crisis_df = supervised[supervised["trade_date"] < c_start_ts].copy().reset_index(drop=True)
    crisis_df = (
        supervised[
            (supervised["trade_date"] >= c_start_ts) & (supervised["trade_date"] <= c_end_ts)
        ]
        .copy()
        .reset_index(drop=True)
    )
    if len(pre_crisis_df) < 100 or len(crisis_df) < 50:
        raise ValueError("Insufficient pre-crisis or crisis rows for out-of-sample stress test.")

    pre_train_end = int(len(pre_crisis_df) * 0.85)
    pre_train_df = pre_crisis_df.iloc[:pre_train_end].copy().reset_index(drop=True)
    pre_val_df = pre_crisis_df.iloc[pre_train_end:].copy().reset_index(drop=True)

    # Zero-leakage assertions: Pre-Train < Pre-Val < Crisis
    if not (pre_train_df["trade_date"].max() < pre_val_df["trade_date"].min()):
        raise AssertionError("Leakage in pre-crisis Train/Val split.")
    if not (pre_val_df["trade_date"].max() < crisis_df["trade_date"].min()):
        raise AssertionError("Leakage between Pre-Crisis Val and 2021-2022 Crisis window.")

    scaler_X_crisis = MinMaxScaler(feature_range=(0.0, 1.0))
    scaler_y_crisis = MinMaxScaler(feature_range=(0.0, 1.0))

    X_tr_scaled = scaler_X_crisis.fit_transform(pre_train_df[feature_names].to_numpy(dtype=float))
    X_va_scaled = scaler_X_crisis.transform(pre_val_df[feature_names].to_numpy(dtype=float))
    X_cr_scaled = scaler_X_crisis.transform(crisis_df[feature_names].to_numpy(dtype=float))

    y_tr_scaled = scaler_y_crisis.fit_transform(
        pre_train_df[TARGET_NEXT_CLOSE].to_numpy(dtype=float).reshape(-1, 1)
    ).ravel()
    y_va_scaled = scaler_y_crisis.transform(
        pre_val_df[TARGET_NEXT_CLOSE].to_numpy(dtype=float).reshape(-1, 1)
    ).ravel()
    y_cr_scaled = scaler_y_crisis.transform(
        crisis_df[TARGET_NEXT_CLOSE].to_numpy(dtype=float).reshape(-1, 1)
    ).ravel()

    seq_ds = build_sequence_sliding_windows(
        X_train=X_tr_scaled.astype(np.float32),
        X_val=X_va_scaled.astype(np.float32),
        X_test=X_cr_scaled.astype(np.float32),
        y_train_scaled=y_tr_scaled.astype(np.float32),
        y_val_scaled=y_va_scaled.astype(np.float32),
        y_test_scaled=y_cr_scaled.astype(np.float32),
        train_df=pre_train_df,
        val_df=pre_val_df,
        test_df=crisis_df,
        scaler_y=scaler_y_crisis,
        base_feature_names=feature_names,
        window_size=win_len,
        price_col="hpg_close",
        target_col=TARGET_NEXT_CLOSE,
    )

    # Causal sliding-window VMD using pre-crisis scaled hpg_close ONLY (zero future leakage)
    full_pre_and_crisis = pd.concat([pre_train_df, pre_val_df, crisis_df], axis=0, ignore_index=True)
    close_scaled_all = scaler_y_crisis.transform(
        full_pre_and_crisis["hpg_close"].to_numpy(dtype=float).reshape(-1, 1)
    ).ravel()

    n_tr = len(pre_train_df)
    n_va = len(pre_val_df)
    n_cr = len(crisis_df)

    idx_tr = np.arange(win_len - 1, n_tr)
    idx_va = np.arange(n_tr, n_tr + n_va)
    idx_cr = np.arange(n_tr + n_va, n_tr + n_va + n_cr)

    k_modes = int(vmd_cfg["k_modes"])
    vmd_kwargs = {
        "window_size": win_len,
        "k_modes": k_modes,
        "alpha": float(vmd_cfg["alpha"]),
        "tau": float(vmd_cfg["tau"]),
        "dc": int(vmd_cfg["dc"]),
        "init": int(vmd_cfg["init"]),
        "tol": float(vmd_cfg["tol"]),
        "include_velocity": include_vel,
    }
    x_temp_tr = _build_causal_vmd_windows(close_scaled_all, idx_tr, **vmd_kwargs)
    x_temp_va = _build_causal_vmd_windows(close_scaled_all, idx_va, **vmd_kwargs)
    x_temp_cr = _build_causal_vmd_windows(close_scaled_all, idx_cr, **vmd_kwargs)

    crisis_ds = DualBranchDataset(
        window_size=win_len,
        decomp_method="vmd",
        n_modes=k_modes,
        spatial_features=feature_names,
        X_spatial_train=seq_ds.X_train,
        X_spatial_val=seq_ds.X_val,
        X_spatial_test=seq_ds.X_test,
        X_temporal_train=x_temp_tr,
        X_temporal_val=x_temp_va,
        X_temporal_test=x_temp_cr,
        anchor_train_scaled=seq_ds.anchor_train_scaled,
        anchor_val_scaled=seq_ds.anchor_val_scaled,
        anchor_test_scaled=seq_ds.anchor_test_scaled,
        y_train_scaled=seq_ds.y_train_scaled,
        y_val_scaled=seq_ds.y_val_scaled,
        y_test_scaled=seq_ds.y_test_scaled,
        y_train_raw=seq_ds.y_train_raw,
        y_val_raw=seq_ds.y_val_raw,
        y_test_raw=seq_ds.y_test_raw,
        train_current_close=seq_ds.train_current_close,
        val_current_close=seq_ds.val_current_close,
        test_current_close=seq_ds.test_current_close,
        train_dates=seq_ds.train_dates,
        val_dates=seq_ds.val_dates,
        test_dates=seq_ds.test_dates,
    )

    logger.info(
        "Training Zero-Leakage Pre-Crisis Proposed_Full_VMD (L=%d, Train=%s..%s [%d], Val=%s..%s [%d], Crisis=%s..%s [%d])",
        win_len,
        pre_train_df["trade_date"].min().date(),
        pre_train_df["trade_date"].max().date(),
        len(idx_tr),
        pre_val_df["trade_date"].min().date(),
        pre_val_df["trade_date"].max().date(),
        len(idx_va),
        crisis_df["trade_date"].min().date(),
        crisis_df["trade_date"].max().date(),
        len(idx_cr),
    )

    out = train_dual_branch_model(
        variant_name="Proposed_Full_VMD_PreCrisis",
        dual_ds=crisis_ds,
        scaler_y=scaler_y_crisis,
        proposed_cfg=proposed_cfg,
        use_spatial=True,
        use_decomp=True,
        use_attention=True,
        direction_threshold=threshold,
        seed=seed,
    )

    preds_df = pd.DataFrame(
        {
            "trade_date": pd.to_datetime(crisis_df["trade_date"]),
            "current_close_vnd": crisis_df["hpg_close"].to_numpy(dtype=np.float64),
            "actual_next_close_vnd": crisis_df[TARGET_NEXT_CLOSE].to_numpy(dtype=np.float64),
            "pred_proposed_vmd": out.test_pred_vnd,
        }
    )

    combined_res = _evaluate_period_slice(
        "crisis_2021_2022", preds_df, backtest_cfg=backtest_cfg, threshold=threshold
    )
    peak_cfg = backtest_cfg["evaluation"]["crisis_periods"]["steel_peak_2021"]
    crash_cfg = backtest_cfg["evaluation"]["crisis_periods"]["steel_crash_2022"]

    peak_slice = preds_df[
        (preds_df["trade_date"] >= pd.Timestamp(peak_cfg["start"]))
        & (preds_df["trade_date"] <= pd.Timestamp(peak_cfg["end"]))
    ].reset_index(drop=True)
    crash_slice = preds_df[
        (preds_df["trade_date"] >= pd.Timestamp(crash_cfg["start"]))
        & (preds_df["trade_date"] <= pd.Timestamp(crash_cfg["end"]))
    ].reset_index(drop=True)

    peak_res = _evaluate_period_slice(
        "steel_peak_2021", peak_slice, backtest_cfg=backtest_cfg, threshold=threshold
    )
    crash_res = _evaluate_period_slice(
        "steel_crash_2022", crash_slice, backtest_cfg=backtest_cfg, threshold=threshold
    )

    # Also evaluate 2025 Tariff Shock on main Test predictions for multi-cycle comparison
    test_pred_path = resolve_project_path("experiments/proposed/proposed_test_predictions.parquet")
    sub_rows = [combined_res, peak_res, crash_res]
    if test_pred_path.exists():
        t_df = pd.read_parquet(test_pred_path)
        t_df["trade_date"] = pd.to_datetime(t_df["trade_date"])
        shock_2025 = t_df[t_df["trade_date"] <= pd.Timestamp("2025-06-30")].rename(
            columns={"pred_Proposed_Full_VMD": "pred_proposed_vmd"}
        )
        if len(shock_2025) >= 10:
            sub_rows.append(
                _evaluate_period_slice(
                    "tariff_shock_2025_q2",
                    shock_2025[["trade_date", "current_close_vnd", "actual_next_close_vnd", "pred_proposed_vmd"]],
                    backtest_cfg=backtest_cfg,
                    threshold=threshold,
                )
            )

    clean_sub_rows = [
        {k: v for k, v in row.items() if k not in {"sim_strategy", "sim_buy_hold"}}
        for row in sub_rows
    ]
    subperiods_df = pd.DataFrame(clean_sub_rows)

    combined_clean = {
        k: v for k, v in combined_res.items() if k not in {"sim_strategy", "sim_buy_hold"}
    }
    combined_clean["lookback_L"] = win_len
    combined_clean["elapsed_sec"] = float(out.elapsed_sec)
    combined_clean["note"] = (
        f"OOS Pre-Crisis (<2021-09) | 2021-2022 Ret={combined_clean['cum_return_pct']:.2f}% vs B&H={combined_clean['buyhold_return_pct']:.2f}% | "
        f"2022 Crash MDD={crash_res['max_drawdown_pct']:.2f}% vs B&H={crash_res['buyhold_mdd_pct']:.2f}%"
    )

    return CrisisStressTestResult(
        crisis_model=out.model,
        scaler_X_crisis=scaler_X_crisis,
        scaler_y_crisis=scaler_y_crisis,
        feature_names=feature_names,
        window_size=win_len,
        crisis_ds=crisis_ds,
        crisis_predictions_df=preds_df,
        crisis_combined_metrics=combined_clean,
        subperiods_df=subperiods_df,
        crisis_temporal_weights=out.test_temporal_weights,
        crisis_branch_weights=out.test_branch_weights,
        train_end_date=str(pre_train_df["trade_date"].max().date()),
        val_end_date=str(pre_val_df["trade_date"].max().date()),
        elapsed_sec=float(out.elapsed_sec),
    )
