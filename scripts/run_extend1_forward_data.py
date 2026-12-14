"""Extend-1: Fetch and synchronize real H2/2026 (2026-06-01 to 2026-12-01) forward-test dataset."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.etl.fetch_global_macro import _fetch_sina_futures, _fetch_yfinance_macro
from src.etl.fetch_vn_equities import fetch_vndirect_equity
from src.features.technical_indicators import build_hpg_feature_matrix
from src.utils.config import load_yaml_config, resolve_project_path
from src.utils.logger import get_logger
from src.utils.seed import GLOBAL_SEED, set_global_seed

logger = get_logger(__name__)

START_BUFFER = "2026-05-15"
END_FORWARD = "2026-12-01"
KEEP_START = "2026-06-01"


def _apply_adjusted_ohlc(df: pd.DataFrame) -> pd.DataFrame:
    """Scale O/H/L consistently by k_t = adj_close / close when dividend adjustments exist."""
    out = df.copy()
    raw_c = out["close_price"].astype(float)
    adj_c = out["adj_close_price"].astype(float)
    ratio = np.where(raw_c > 0, adj_c / raw_c, 1.0)
    out["adj_open"] = (out["open_price"].astype(float) * ratio).round(2)
    out["adj_high"] = (out["high_price"].astype(float) * ratio).round(2)
    out["adj_low"] = (out["low_price"].astype(float) * ratio).round(2)
    out["adj_close"] = adj_c.round(2)
    return out


def _causal_locf_align(
    axis_dates: pd.Series,
    source_df: pd.DataFrame,
    date_col: str,
    value_cols: list[str],
    lag_days: int = 0,
) -> pd.DataFrame:
    """Strictly causal LOCF alignment (trade_date <= axis_date - lag_days)."""
    left = pd.DataFrame({"axis_dt": pd.to_datetime(axis_dates).astype("datetime64[ns]")})
    if lag_days > 0:
        left["lookup_dt"] = (left["axis_dt"] - pd.Timedelta(days=lag_days)).astype("datetime64[ns]")
    else:
        left["lookup_dt"] = left["axis_dt"]
    left = left.sort_values("lookup_dt")

    right = source_df[[date_col, *value_cols]].copy()
    right["src_dt"] = pd.to_datetime(right[date_col]).astype("datetime64[ns]")
    right = right.sort_values("src_dt").drop_duplicates(subset=["src_dt"], keep="last")

    merged = pd.merge_asof(
        left,
        right,
        left_on="lookup_dt",
        right_on="src_dt",
        direction="backward",
    )
    merged = merged.sort_values("axis_dt").reset_index(drop=True)
    return merged[value_cols]


def main() -> None:
    set_global_seed(GLOBAL_SEED)
    master_hist = pd.read_parquet(resolve_project_path("data/processed/master_dataset.parquet"))
    master_hist["trade_date"] = pd.to_datetime(master_hist["trade_date"])
    hist_max_dt = master_hist["trade_date"].max()
    logger.info("Loaded historical master_dataset: %d rows (max=%s)", len(master_hist), hist_max_dt.date())

    # 1. Fetch H2/2026 live VN equities via VNDIRECT (consistent adjusted OHLC with CafeF seam)
    hpg = _apply_adjusted_ohlc(fetch_vndirect_equity("HPG", START_BUFFER, END_FORWARD))
    hsg = _apply_adjusted_ohlc(fetch_vndirect_equity("HSG", START_BUFFER, END_FORWARD))
    nkg = _apply_adjusted_ohlc(fetch_vndirect_equity("NKG", START_BUFFER, END_FORWARD))
    vni = _apply_adjusted_ohlc(fetch_vndirect_equity("VNINDEX", START_BUFFER, END_FORWARD, is_index=True))

    # 2. Fetch H2/2026 global steel commodities & macro factors
    iron = _fetch_yfinance_macro("IRON_ORE", "TIO=F", "USD/ton", START_BUFFER, END_FORWARD, 40.0, 400.0)
    coal = _fetch_sina_futures("COKING_COAL", "JM0", "CNY/ton", START_BUFFER, END_FORWARD, 400.0, 6000.0)
    hrc = _fetch_yfinance_macro("HRC_STEEL", "HRC=F", "USD/short ton", START_BUFFER, END_FORWARD, 300.0, 3000.0)
    usdvnd = _fetch_yfinance_macro("USDVND", "VND=X", "VND/USD", START_BUFFER, END_FORWARD, 15000.0, 35000.0)
    dxy = _fetch_yfinance_macro("DXY", "DX-Y.NYB", "Index", START_BUFFER, END_FORWARD, 70.0, 140.0)

    # Filter strictly new HPG trading dates > 2026-06-30
    hpg["dt"] = pd.to_datetime(hpg["trade_date"])
    hpg_new = hpg[hpg["dt"] > hist_max_dt].sort_values("dt").reset_index(drop=True)
    if hpg_new.empty:
        raise RuntimeError("No new HPG trading sessions found after 2026-06-30.")

    axis = hpg_new["dt"]
    hsg_aligned = _causal_locf_align(axis, hsg, "trade_date", ["adj_close", "volume"])
    nkg_aligned = _causal_locf_align(axis, nkg, "trade_date", ["adj_close", "volume"])
    vni_aligned = _causal_locf_align(axis, vni, "trade_date", ["adj_close", "volume"])
    iron_aligned = _causal_locf_align(axis, iron, "trade_date", ["price_value"])
    coal_aligned = _causal_locf_align(axis, coal, "trade_date", ["price_value"])
    hrc_aligned = _causal_locf_align(axis, hrc, "trade_date", ["price_value"])
    fx_aligned = _causal_locf_align(axis, usdvnd, "trade_date", ["price_value"])
    dxy_aligned = _causal_locf_align(axis, dxy, "trade_date", ["price_value"], lag_days=1)

    new_master = pd.DataFrame({
        "trade_date": hpg_new["dt"],
        "hpg_open": hpg_new["adj_open"].astype(float),
        "hpg_high": hpg_new["adj_high"].astype(float),
        "hpg_low": hpg_new["adj_low"].astype(float),
        "hpg_close": hpg_new["adj_close"].astype(float),
        "hpg_raw_close": hpg_new["close_price"].astype(float),
        "hpg_volume": hpg_new["volume"].astype("int64"),
        "hpg_turnover": hpg_new["turnover"].astype(float),
        "hpg_log_return": np.nan,
        "hsg_close": hsg_aligned["adj_close"].astype(float),
        "hsg_volume": hsg_aligned["volume"].astype("int64"),
        "nkg_close": nkg_aligned["adj_close"].astype(float),
        "nkg_volume": nkg_aligned["volume"].astype("int64"),
        "vnindex_close": vni_aligned["adj_close"].astype(float),
        "vnindex_volume": vni_aligned["volume"].astype("int64"),
        "iron_ore_price": iron_aligned["price_value"].astype(float),
        "coking_coal_price": coal_aligned["price_value"].astype(float),
        "hrc_steel_price": hrc_aligned["price_value"].astype(float),
        "usdvnd_rate": fx_aligned["price_value"].astype(float),
        "dxy_index_lag1": dxy_aligned["price_value"].astype(float),
        "iron_ore_lag_days": 0,
        "hrc_steel_lag_days": 0,
        "dxy_lag_days": 1,
        "is_complete_row": True,
    })

    # Combine with full historical master so OBV, EMA_50, SMA_60, RSI_14 stay 100% continuous
    combined_master = pd.concat([master_hist, new_master], axis=0, ignore_index=True)
    combined_master = combined_master.sort_values("trade_date").drop_duplicates("trade_date", keep="last").reset_index(drop=True)
    combined_master["hpg_log_return"] = np.log(combined_master["hpg_close"] / combined_master["hpg_close"].shift(1))

    features_cfg = load_yaml_config("features_config.yaml").get("technical_indicators", {})
    full_features = build_hpg_feature_matrix(combined_master, feature_cfg=features_cfg)

    # Slice 2026-06-01 .. 2026-12-01 (June serves as L*=10 buffer; July 1 .. Dec 1 is Forward Test)
    fwd_df = full_features[full_features["trade_date"] >= pd.to_datetime(KEEP_START)].copy().reset_index(drop=True)

    meta = json.loads(resolve_project_path("data/processed/splits/split_metadata.json").read_text(encoding="utf-8"))
    expected_features = list(meta["feature_names"])
    assert len(expected_features) == 42
    missing_cols = [c for c in expected_features if c not in fwd_df.columns]
    if missing_cols:
        raise KeyError(f"Missing expected feature columns: {missing_cols}")

    if not np.isfinite(fwd_df[expected_features].to_numpy(dtype=float)).all():
        raise ValueError("Non-finite values detected in forward_test_h2_2026 features!")

    # Attach raw open/close for HOSE ATO/ATC simulation
    raw_ohlc_all = pd.concat([
        master_hist[["trade_date", "hpg_open", "hpg_high", "hpg_low", "hpg_close"]],
        new_master[["trade_date", "hpg_open", "hpg_high", "hpg_low", "hpg_close"]],
    ], axis=0, ignore_index=True).drop_duplicates("trade_date", keep="last")
    raw_ohlc_all["trade_date"] = pd.to_datetime(raw_ohlc_all["trade_date"])

    # Verify dividend consistency in H2/2026
    div_diffs = int((hpg_new["close_price"] - hpg_new["adj_close_price"]).abs().gt(1e-3).sum())
    logger.info("H2/2026 HPG dividend-adjustment difference days: %d", div_diffs)

    out_path = resolve_project_path("data/forward_test_h2_2026.parquet")
    fwd_df.to_parquet(out_path, index=False, engine="pyarrow")
    logger.info(
        "Saved forward_test_h2_2026.parquet: %d rows (%s -> %s), %d features, 0 NaN/Inf.",
        len(fwd_df),
        fwd_df["trade_date"].min().date(),
        fwd_df["trade_date"].max().date(),
        len(expected_features),
    )


if __name__ == "__main__":
    main()
