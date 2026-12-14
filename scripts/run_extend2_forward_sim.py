"""Extend-2: Run frozen DualBranchHybridNet H2/2026 forward inference and 100M VND HOSE simulation."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.backtesting.live_sim_100m import (
    simulate_hose_100m_portfolio,
    simulate_hose_buy_and_hold_100m,
)
from src.features.decomposition import decompose_window_vmd
from src.features.splitter import inverse_transform_target
from src.models.proposed.dual_branch_net import DualBranchHybridNet, _append_causal_velocity
from src.utils.config import load_yaml_config, resolve_project_path
from src.utils.logger import get_logger
from src.utils.seed import GLOBAL_SEED, set_global_seed

logger = get_logger(__name__)


def main() -> None:
    set_global_seed(GLOBAL_SEED)

    # 1. Load frozen artifacts (pre-2026-07-01)
    ckpt_path = resolve_project_path("experiments/proposed/saved_models/proposed_full_vmd_L10.pt")
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    params = ckpt["proposed_params"]
    win_len = int(ckpt["window_size"])  # L* = 10

    splits_dir = resolve_project_path("data/processed/splits")
    scaler_X = joblib.load(splits_dir / "scaler_X.joblib")
    scaler_y = joblib.load(splits_dir / "scaler_y.joblib")
    split_meta = json.loads((splits_dir / "split_metadata.json").read_text(encoding="utf-8"))
    feature_names = list(split_meta["feature_names"])

    models_cfg = load_yaml_config("models_config.yaml")
    vmd_cfg = models_cfg["decomposition"]["vmd"]

    # 2. Load H2/2026 dataset (2026-06-01..2026-12-01)
    fwd_df = pd.read_parquet(resolve_project_path("data/forward_test_h2_2026.parquet"))
    fwd_df["trade_date"] = pd.to_datetime(fwd_df["trade_date"])
    fwd_df = fwd_df.sort_values("trade_date").reset_index(drop=True)

    # Transform features strictly using frozen Train-fitted scaler_X
    X_scaled = scaler_X.transform(fwd_df[feature_names].to_numpy(dtype=np.float64)).astype(np.float32)
    hpg_close_idx = feature_names.index("hpg_close")
    close_scaled_series = X_scaled[:, hpg_close_idx].astype(np.float64)
    hpg_close_raw = fwd_df["hpg_close"].to_numpy(dtype=np.float64)
    anchor_scaled_all = scaler_y.transform(hpg_close_raw.reshape(-1, 1)).ravel().astype(np.float32)

    # 3. Identify H2/2026 trading sessions (>= 2026-07-01).
    # Signal for session t is generated causally at close of anchor session t - 1 using [t - L, ..., t - 1].
    h2_mask = fwd_df["trade_date"] >= pd.to_datetime("2026-07-01")
    h2_indices = np.where(h2_mask.to_numpy())[0]
    if h2_indices[0] < win_len:
        raise ValueError(f"Insufficient June buffer ({h2_indices[0]} rows) for L={win_len}.")

    anchor_indices = h2_indices - 1
    n_h2 = len(h2_indices)
    x_spatial_batch = np.empty((n_h2, win_len, len(feature_names)), dtype=np.float32)
    x_vmd_batch = np.empty((n_h2, win_len, int(vmd_cfg["k_modes"])), dtype=np.float32)
    anchor_batch = anchor_scaled_all[anchor_indices]

    for pos, a_idx in enumerate(anchor_indices):
        x_spatial_batch[pos] = X_scaled[a_idx - win_len + 1 : a_idx + 1]
        win_1d = close_scaled_series[a_idx - win_len + 1 : a_idx + 1]
        x_vmd_batch[pos] = decompose_window_vmd(
            win_1d,
            k_modes=int(vmd_cfg["k_modes"]),
            alpha=float(vmd_cfg["alpha"]),
            tau=float(vmd_cfg["tau"]),
            dc=int(vmd_cfg["dc"]),
            init=int(vmd_cfg["init"]),
            tol=float(vmd_cfg["tol"]),
        ).astype(np.float32)

    x_temporal_batch = _append_causal_velocity(x_vmd_batch)

    # 4. Instantiate and run frozen DualBranchHybridNet inference
    model = DualBranchHybridNet(
        spatial_dim=len(feature_names),
        temporal_dim=x_temporal_batch.shape[2],
        spatial_filters=int(params.get("spatial_cnn_filters", 96)),
        spatial_kernel_size=int(params.get("spatial_kernel_size", 3)),
        spatial_dilation_rates=list(params.get("spatial_dilation_rates", [1, 2])),
        temporal_hidden=int(params.get("temporal_lstm_hidden", 64)),
        temporal_layers=int(params.get("temporal_lstm_layers", 2)),
        attention_dim=int(params.get("attention_dim", 64)),
        pred_hidden_dim=int(params.get("prediction_hidden_dim", 64)),
        dropout=float(params.get("dropout", 0.217)),
        use_spatial=bool(ckpt["use_spatial"]),
        use_attention=bool(ckpt["use_attention"]),
        use_anchor_skip=bool(params.get("use_anchor_skip", True)),
    )
    model.load_state_dict(ckpt["state_dict"])
    model.eval()

    with torch.no_grad():
        pred_scaled, weights = model(
            torch.from_numpy(x_spatial_batch),
            torch.from_numpy(x_temporal_batch),
            torch.from_numpy(anchor_batch),
            return_weights=True,
        )
    pred_vnd = inverse_transform_target(scaler_y, pred_scaled.squeeze(-1).numpy())

    anchor_close_vnd = hpg_close_raw[anchor_indices]
    pred_returns = (pred_vnd - anchor_close_vnd) / anchor_close_vnd
    signal_dates = fwd_df["trade_date"].iloc[anchor_indices].dt.strftime("%Y-%m-%d").to_numpy()
    h2_df = fwd_df.iloc[h2_indices].copy().reset_index(drop=True)

    # 5. Run 100M VND HOSE Portfolio Simulation & Buy-and-Hold Benchmark
    sim_prop = simulate_hose_100m_portfolio(
        session_df=h2_df,
        pred_returns=pred_returns,
        signal_dates=signal_dates,
        strategy_name="Proposed_Full_VMD (100M HOSE)",
        initial_capital_vnd=100_000_000.0,
        entry_threshold=0.005,
        exit_threshold=0.0,
        liquidate_at_end=True,
    )
    sim_bh = simulate_hose_buy_and_hold_100m(
        session_df=h2_df,
        initial_capital_vnd=100_000_000.0,
    )

    # Attach vnindex_close, predicted price, and branch gate weights to daily NAV output
    daily_out = sim_prop.daily_nav.copy()
    daily_out["signal_date"] = signal_dates
    daily_out["pred_next_close_vnd"] = pred_vnd
    daily_out["bh_nav_vnd"] = sim_bh.daily_nav["nav_vnd"].to_numpy()
    daily_out["bh_drawdown_pct"] = sim_bh.daily_nav["drawdown_pct"].to_numpy()
    daily_out["vnindex_close"] = h2_df["vnindex_close"].to_numpy()
    bw = weights["branch_weights"].numpy()
    daily_out["spatial_gate_weight"] = bw[:, 0]
    daily_out["temporal_gate_weight"] = bw[:, 1]

    exp_dir = resolve_project_path("experiments")
    tradelog_path = exp_dir / "forward_test_100m_tradelog.csv"
    nav_path = exp_dir / "forward_test_100m_daily_nav.csv"
    bh_tradelog_path = exp_dir / "forward_test_100m_bh_tradelog.csv"

    sim_prop.trade_log.to_csv(tradelog_path, index=False)
    daily_out.to_csv(nav_path, index=False)
    sim_bh.trade_log.to_csv(bh_tradelog_path, index=False)

    logger.info(
        "REV-13 H2/2026 Sim Complete (%d sessions): Proposed Ending NAV = %.0f VND (%.2f%%) | "
        "B&H Ending NAV = %.0f VND (%.2f%%) | Buys=%d Sells=%d BlockedT25=%d | Total Fees=%.0f VND",
        n_h2,
        sim_prop.ending_nav_vnd,
        sim_prop.net_return_pct,
        sim_bh.ending_nav_vnd,
        sim_bh.net_return_pct,
        sim_prop.num_buys,
        sim_prop.num_sells,
        sim_prop.t25_blocked_sells,
        sim_prop.total_fees_vnd,
    )


if __name__ == "__main__":
    main()
