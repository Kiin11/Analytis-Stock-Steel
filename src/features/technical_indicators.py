"""Financial technical indicators, HPG multi-asset feature engineering, and supervised targets."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sqlalchemy import text

from src.utils.config import load_yaml_config, resolve_project_path
from src.utils.db import get_engine
from src.utils.logger import get_logger
from src.utils.seed import GLOBAL_SEED, set_global_seed

logger = get_logger(__name__)

TARGET_TREND_COL = "target_trend"
TARGET_RETURN_COL = "target_next_return"
TARGET_CLOSE_COL = "target_next_close"
TARGET_COLS = [TARGET_TREND_COL, TARGET_RETURN_COL, TARGET_CLOSE_COL]

# 16 series covering all 15 required technical indicators from CODE_RULES.md
HPG_TECHNICAL_INDICATOR_COLS: tuple[str, ...] = (
    "rsi_14",
    "stoch_k_14",
    "stoch_d_3",
    "macd_line",
    "macd_signal",
    "macd_hist",
    "ema_10",
    "ema_20",
    "ema_50",
    "sma_20",
    "sma_60",
    "bb_upper_20",
    "bb_middle_20",
    "bb_lower_20",
    "atr_14",
    "obv",
)

HPG_LOG_RETURN_SOURCE_MAP: dict[str, str] = {
    "hpg_close": "hpg_log_return",
    "hsg_close": "hsg_log_return",
    "nkg_close": "nkg_log_return",
    "vnindex_close": "vnindex_log_return",
    "iron_ore_price": "iron_ore_log_return",
    "coking_coal_price": "coking_coal_log_return",
    "hrc_steel_price": "hrc_steel_log_return",
    "usdvnd_rate": "usdvnd_log_return",
    "dxy_index_lag1": "dxy_log_return",
}

HPG_METADATA_EXCLUDED_COLS: frozenset[str] = frozenset(
    {
        "trade_date",
        "hpg_raw_close",
        "iron_ore_lag_days",
        "hrc_steel_lag_days",
        "dxy_lag_days",
        "is_complete_row",
    }
)


def compute_rsi(close: pd.Series, window: int = 14) -> pd.Series:
    """Compute Relative Strength Index (RSI) using Wilder's exponential smoothing.

    Args:
        close: Price series ordered chronologically.
        window: Look-back smoothing window (default 14).

    Returns:
        RSI series in ``[0, 100]`` with leading warm-up rows preserved as ``NaN``.
    """
    delta = close.diff()
    gain = delta.clip(lower=0.0)
    loss = -delta.clip(upper=0.0)

    avg_gain = gain.ewm(alpha=1.0 / window, min_periods=window, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1.0 / window, min_periods=window, adjust=False).mean()

    rs = avg_gain / avg_loss.replace(0.0, np.nan)
    rsi = 100.0 - (100.0 / (1.0 + rs))

    # Handle post-warmup zero-loss edge cases without masking leading warm-up NaNs.
    valid_mask = avg_gain.notna() & avg_loss.notna()
    zero_loss_gain_pos = valid_mask & (avg_loss == 0.0) & (avg_gain > 0.0)
    zero_both = valid_mask & (avg_loss == 0.0) & (avg_gain == 0.0)
    return rsi.mask(zero_loss_gain_pos, 100.0).mask(zero_both, 50.0)


def compute_macd(
    close: pd.Series,
    fast_span: int = 12,
    slow_span: int = 26,
    signal_span: int = 9,
) -> tuple[pd.Series, pd.Series, pd.Series]:
    """Compute MACD line, Signal line, and Histogram."""
    ema_fast = close.ewm(span=fast_span, adjust=False).mean()
    ema_slow = close.ewm(span=slow_span, adjust=False).mean()
    macd_line = ema_fast - ema_slow
    signal_line = macd_line.ewm(span=signal_span, adjust=False).mean()
    histogram = macd_line - signal_line
    return macd_line, signal_line, histogram


def compute_bollinger_bands(
    close: pd.Series,
    window: int = 20,
    num_std: float = 2.0,
) -> tuple[pd.Series, pd.Series, pd.Series, pd.Series, pd.Series]:
    """Compute Bollinger Bands (middle, upper, lower, %B, bandwidth)."""
    middle = close.rolling(window=window).mean()
    std = close.rolling(window=window).std()
    upper = middle + num_std * std
    lower = middle - num_std * std

    band_range = (upper - lower).replace(0.0, np.nan)
    percent_b = (close - lower) / band_range
    bandwidth = band_range / middle.replace(0.0, np.nan)
    return middle, upper, lower, percent_b, bandwidth


def compute_atr(
    high: pd.Series,
    low: pd.Series,
    close: pd.Series,
    window: int = 14,
) -> pd.Series:
    """Compute Average True Range (ATR)."""
    prev_close = close.shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    return tr.ewm(alpha=1.0 / window, min_periods=window, adjust=False).mean()


def compute_stochastic_oscillator(
    high: pd.Series,
    low: pd.Series,
    close: pd.Series,
    k_window: int = 14,
    d_window: int = 3,
) -> tuple[pd.Series, pd.Series]:
    """Compute Stochastic Oscillator (%K and %D)."""
    lowest_low = low.rolling(window=k_window).min()
    highest_high = high.rolling(window=k_window).max()
    denom = (highest_high - lowest_low).replace(0.0, np.nan)
    percent_k = (100.0 * (close - lowest_low) / denom).clip(lower=0.0, upper=100.0)
    percent_d = percent_k.rolling(window=d_window).mean()
    return percent_k, percent_d


def compute_obv(close: pd.Series, volume: pd.Series) -> pd.Series:
    """Compute On-Balance Volume (OBV)."""
    direction = np.sign(close.diff()).fillna(0.0)
    return (direction * volume).cumsum()


def build_technical_features(
    df: pd.DataFrame,
    feature_cfg: dict[str, Any] | None = None,
) -> pd.DataFrame:
    """Add technical analysis indicators using ONLY past and current bar data (no lookahead).

    Args:
        df: Standardized OHLCV DataFrame indexed by Date.
        feature_cfg: Optional dictionary of indicator window parameters.

    Returns:
        DataFrame containing original OHLCV columns plus engineered features.
    """
    cfg = feature_cfg or {}
    sma_windows = cfg.get("sma_windows", [5, 10, 20, 50])
    ema_windows = cfg.get("ema_windows", [12, 26])
    rsi_window = int(cfg.get("rsi_window", 14))
    bb_window = int(cfg.get("bb_window", 20))
    bb_std = float(cfg.get("bb_std", 2.0))
    atr_window = int(cfg.get("atr_window", 14))
    lag_returns = cfg.get("lag_returns", [1, 2, 3, 5, 10])
    vol_windows = cfg.get("volatility_windows", [5, 10, 20])

    out = df.copy()
    close = out["Close"]
    high = out["High"]
    low = out["Low"]
    open_ = out["Open"]
    volume = out["Volume"]

    # Price action & intraday structure
    out["return_1d"] = close.pct_change()
    out["log_return_1d"] = np.log(close / close.shift(1))
    out["high_low_pct"] = (high - low) / close
    out["close_open_pct"] = (close - open_) / open_

    # Lagged returns
    for lag in lag_returns:
        out[f"return_lag_{lag}"] = close.pct_change(periods=lag)

    # Rolling volatility (annualized proxy)
    for w in vol_windows:
        out[f"volatility_{w}"] = out["log_return_1d"].rolling(window=w).std() * np.sqrt(252)

    # Moving averages & relative distance to price
    for w in sma_windows:
        sma = close.rolling(window=w).mean()
        out[f"sma_{w}"] = sma
        out[f"close_to_sma_{w}"] = (close - sma) / sma

    for w in ema_windows:
        ema = close.ewm(span=w, adjust=False).mean()
        out[f"ema_{w}"] = ema
        out[f"close_to_ema_{w}"] = (close - ema) / ema

    # Moving average crossover ratios
    if 5 in sma_windows and 20 in sma_windows:
        out["sma_5_20_ratio"] = out["sma_5"] / out["sma_20"] - 1.0
    if 10 in sma_windows and 50 in sma_windows:
        out["sma_10_50_ratio"] = out["sma_10"] / out["sma_50"] - 1.0

    # Momentum indicators
    out["rsi"] = compute_rsi(close, window=rsi_window)
    macd_line, signal_line, macd_hist = compute_macd(close)
    out["macd"] = macd_line
    out["macd_signal"] = signal_line
    out["macd_hist"] = macd_hist

    stoch_k, stoch_d = compute_stochastic_oscillator(high, low, close)
    out["stoch_k"] = stoch_k
    out["stoch_d"] = stoch_d
    out["roc_10"] = close.pct_change(periods=10)

    # Volatility & Bollinger Bands
    bb_mid, bb_upper, bb_lower, bb_pct_b, bb_width = compute_bollinger_bands(
        close, window=bb_window, num_std=bb_std
    )
    out["bb_middle"] = bb_mid
    out["bb_upper"] = bb_upper
    out["bb_lower"] = bb_lower
    out["bb_percent_b"] = bb_pct_b
    out["bb_bandwidth"] = bb_width

    atr = compute_atr(high, low, close, window=atr_window)
    out["atr"] = atr
    out["atr_pct"] = atr / close

    # Volume indicators
    vol_sma_20 = volume.rolling(window=20).mean().replace(0.0, np.nan)
    out["volume_ratio_20"] = volume / vol_sma_20
    out["volume_change_1d"] = volume.pct_change().replace([np.inf, -np.inf], np.nan)
    obv = compute_obv(close, volume)
    out["obv_pct_change_5"] = obv.pct_change(periods=5).replace([np.inf, -np.inf], np.nan)

    # Calendar / cyclical features
    if isinstance(out.index, pd.DatetimeIndex):
        out["day_of_week"] = out.index.day_of_week
        out["month"] = out.index.month

    return out


def add_targets(df: pd.DataFrame, horizon: int = 1) -> pd.DataFrame:
    """Attach forward-looking regression and classification targets.

    - target_next_close: Close[t + horizon]
    - target_next_return: (Close[t + horizon] - Close[t]) / Close[t]
    - target_trend: 1 if Close[t + horizon] > Close[t] else 0
    """
    out = df.copy()
    future_close = out["Close"].shift(-horizon)
    out[TARGET_CLOSE_COL] = future_close
    out[TARGET_RETURN_COL] = (future_close - out["Close"]) / out["Close"]
    out[TARGET_TREND_COL] = (future_close > out["Close"]).astype(int)
    return out


def get_feature_columns(df: pd.DataFrame) -> list[str]:
    """Return engineered feature column names (excluding raw targets and non-stationary levels)."""
    excluded = set(TARGET_COLS) | {
        "Open",
        "High",
        "Low",
        "Close",
        "Volume",
        "bb_middle",
        "bb_upper",
        "bb_lower",
        "atr",
    }
    # Exclude raw SMA/EMA price levels so tree/linear models rely on stationary ratios
    for col in df.columns:
        if col.startswith(("sma_", "ema_")) and not col.endswith("_ratio"):
            excluded.add(col)

    return [col for col in df.columns if col not in excluded]


# ---------------------------------------------------------------------------
# Phase 2 (T2.1): HPG Multi-Asset Adjusted Feature Engineering Pipeline
# ---------------------------------------------------------------------------


def validate_adjusted_ohlc(df: pd.DataFrame, tolerance: float = 0.05) -> None:
    """Validate adjusted OHLC consistency, chronological ordering, and asset positivity.

    Args:
        df: Master dataset DataFrame with HPG OHLCV and peer/macro columns.
        tolerance: Rounding tolerance (VND) for SQL-rounded adjusted OHLC checks.

    Raises:
        ValueError: If required columns are missing, dates are out of order,
            or price/volume invariants are violated.
    """
    required_cols = [
        "trade_date",
        "hpg_open",
        "hpg_high",
        "hpg_low",
        "hpg_close",
        "hpg_volume",
        "hsg_close",
        "nkg_close",
        "vnindex_close",
        "iron_ore_price",
        "coking_coal_price",
        "hrc_steel_price",
        "usdvnd_rate",
        "dxy_index_lag1",
    ]
    missing = [col for col in required_cols if col not in df.columns]
    if missing:
        raise ValueError(f"Master dataset missing required columns: {missing}")

    if df.empty:
        raise ValueError("Master dataset is empty.")

    dates = pd.to_datetime(df["trade_date"])
    if not dates.is_monotonic_increasing:
        raise ValueError("trade_date must be monotonically increasing (no shuffling).")
    if not dates.is_unique:
        raise ValueError("trade_date contains duplicate trading sessions.")

    positive_price_cols = [
        "hpg_open",
        "hpg_high",
        "hpg_low",
        "hpg_close",
        "hsg_close",
        "nkg_close",
        "vnindex_close",
        "iron_ore_price",
        "coking_coal_price",
        "hrc_steel_price",
        "usdvnd_rate",
        "dxy_index_lag1",
    ]
    for col in positive_price_cols:
        series = df[col].astype(float)
        if series.isna().any() or not np.isfinite(series).all():
            raise ValueError(f"Column {col} contains NaN or infinite values.")
        if (series <= 0.0).any():
            raise ValueError(f"Column {col} contains non-positive values (<= 0).")

    if (df["hpg_volume"].astype(float) < 0.0).any():
        raise ValueError("Column hpg_volume contains negative values.")

    if (df["hpg_high"] < df["hpg_low"]).any():
        raise ValueError("Adjusted OHLC violation: found hpg_high < hpg_low.")
    if (df["hpg_high"] + tolerance < df["hpg_close"]).any():
        raise ValueError("Adjusted OHLC violation: found hpg_high < hpg_close.")
    if (df["hpg_close"] + tolerance < df["hpg_low"]).any():
        raise ValueError("Adjusted OHLC violation: found hpg_close < hpg_low.")

    open_outliers = int(
        ((df["hpg_open"] > df["hpg_high"] + tolerance) | (df["hpg_open"] < df["hpg_low"] - tolerance))
        .sum()
    )
    if open_outliers > 0:
        logger.warning(
            "Detected %d historical sessions where hpg_open lies outside [hpg_low, hpg_high] "
            "(source CafeF quirk; ATR/Stochastic use High/Low/Close only).",
            open_outliers,
        )


def load_master_dataset(
    features_config_path: str | Path = "features_config.yaml",
    db_config_path: str | Path = "db_config.yaml",
    from_db: bool = False,
) -> pd.DataFrame:
    """Load the HPG-aligned master dataset from Parquet snapshot or PostgreSQL view.

    Args:
        features_config_path: Filename or path to ``features_config.yaml``.
        db_config_path: Filename or path to ``db_config.yaml``.
        from_db: If True, query ``vw_hpg_master_dataset`` from PostgreSQL;
            otherwise load the Parquet snapshot configured in ``features_config.yaml``.

    Returns:
        Master DataFrame sorted by ``trade_date`` ascending.
    """
    feat_cfg = load_yaml_config(features_config_path)
    db_cfg = load_yaml_config(db_config_path)

    if from_db:
        master_view = db_cfg["schema"].get("master_view_alias", "vw_hpg_master_dataset")
        engine = get_engine()
        with engine.connect() as conn:
            df = pd.read_sql(
                text(f"SELECT * FROM {master_view} ORDER BY trade_date ASC;"),
                conn,
            )
        logger.info("Loaded %d rows from PostgreSQL view %s.", len(df), master_view)
    else:
        parquet_rel = feat_cfg["data_universe"].get(
            "master_parquet_path",
            db_cfg["etl"]["master_parquet_path"],
        )
        parquet_path = resolve_project_path(parquet_rel)
        if not parquet_path.exists():
            raise FileNotFoundError(f"Master dataset Parquet not found: {parquet_path}")
        df = pd.read_parquet(parquet_path)
        logger.info("Loaded %d rows from %s.", len(df), parquet_path)

    df = df.copy()
    df["trade_date"] = pd.to_datetime(df["trade_date"])
    df = df.sort_values("trade_date", kind="mergesort").reset_index(drop=True)
    return df


def build_hpg_feature_matrix(
    master_df: pd.DataFrame,
    feature_cfg: dict[str, Any] | None = None,
) -> pd.DataFrame:
    """Compute the 15 causal technical indicators and multi-asset log-returns for HPG.

    All indicators are computed strictly causally on adjusted HPG OHLCV columns
    (``hpg_open``, ``hpg_high``, ``hpg_low``, ``hpg_close``, ``hpg_volume``).
    Warm-up rows at the beginning of the series (e.g., first 59 rows for ``SMA_60``)
    are dropped cleanly when ``warmup_drop`` is enabled so zero NaN/Inf values remain.

    Args:
        master_df: HPG-aligned master dataset from Phase 1.
        feature_cfg: Optional ``technical_indicators`` dict; if omitted, loaded from
            ``configs/features_config.yaml``.

    Returns:
        Clean, leakage-free DataFrame sorted by ``trade_date`` ascending.
    """
    validate_adjusted_ohlc(master_df)

    if feature_cfg is None:
        full_cfg = load_yaml_config("features_config.yaml")
        cfg = full_cfg.get("technical_indicators", {})
    else:
        cfg = feature_cfg

    rsi_window = int(cfg.get("rsi", {}).get("window", 14))
    stoch_cfg = cfg.get("stochastic", {})
    stoch_k_win = int(stoch_cfg.get("k_window", 14))
    stoch_d_win = int(stoch_cfg.get("d_window", 3))
    macd_cfg = cfg.get("macd", {})
    macd_fast = int(macd_cfg.get("fast", 12))
    macd_slow = int(macd_cfg.get("slow", 26))
    macd_signal = int(macd_cfg.get("signal", 9))
    ema_windows = [int(w) for w in cfg.get("ema_windows", [10, 20, 50])]
    sma_windows = [int(w) for w in cfg.get("sma_windows", [20, 60])]
    bb_cfg = cfg.get("bollinger_bands", {})
    bb_window = int(bb_cfg.get("window", 20))
    bb_std = float(bb_cfg.get("std", 2.0))
    atr_window = int(cfg.get("atr", {}).get("window", 14))
    use_obv = bool(cfg.get("obv", True))
    include_log_return = bool(cfg.get("include_log_return", True))
    warmup_drop = bool(cfg.get("warmup_drop", True))

    out = master_df.copy()
    out["trade_date"] = pd.to_datetime(out["trade_date"])

    open_ = out["hpg_open"].astype(float)
    high = out["hpg_high"].astype(float)
    low = out["hpg_low"].astype(float)
    close = out["hpg_close"].astype(float)
    volume = out["hpg_volume"].astype(float)

    # Keep explicit float64 adjusted OHLCV columns
    out["hpg_open"] = open_
    out["hpg_high"] = high
    out["hpg_low"] = low
    out["hpg_close"] = close
    out["hpg_volume"] = volume

    engineered_cols: list[str] = []

    # 1. Momentum: RSI(14), Stochastic(%K, %D), MACD(Line, Signal, Hist)
    rsi_col = f"rsi_{rsi_window}"
    out[rsi_col] = compute_rsi(close, window=rsi_window)
    engineered_cols.append(rsi_col)

    stoch_k, stoch_d = compute_stochastic_oscillator(
        high, low, close, k_window=stoch_k_win, d_window=stoch_d_win
    )
    stoch_k_col = f"stoch_k_{stoch_k_win}"
    stoch_d_col = f"stoch_d_{stoch_d_win}"
    out[stoch_k_col] = stoch_k
    out[stoch_d_col] = stoch_d
    engineered_cols.extend([stoch_k_col, stoch_d_col])

    macd_line, signal_line, macd_hist = compute_macd(
        close,
        fast_span=macd_fast,
        slow_span=macd_slow,
        signal_span=macd_signal,
    )
    out["macd_line"] = macd_line
    out["macd_signal"] = signal_line
    out["macd_hist"] = macd_hist
    engineered_cols.extend(["macd_line", "macd_signal", "macd_hist"])

    # 2. Trend: EMA(10, 20, 50), SMA(20, 60), Bollinger Bands(20, 2.0)
    for w in ema_windows:
        col = f"ema_{w}"
        out[col] = close.ewm(span=w, adjust=False).mean()
        engineered_cols.append(col)

    for w in sma_windows:
        col = f"sma_{w}"
        out[col] = close.rolling(window=w).mean()
        engineered_cols.append(col)

    bb_mid, bb_upper, bb_lower, _, _ = compute_bollinger_bands(
        close, window=bb_window, num_std=bb_std
    )
    bb_upper_col = f"bb_upper_{bb_window}"
    bb_mid_col = f"bb_middle_{bb_window}"
    bb_lower_col = f"bb_lower_{bb_window}"
    out[bb_upper_col] = bb_upper
    out[bb_mid_col] = bb_mid
    out[bb_lower_col] = bb_lower
    engineered_cols.extend([bb_upper_col, bb_mid_col, bb_lower_col])

    # 3. Volatility & Money Flow: ATR(14), OBV
    atr_col = f"atr_{atr_window}"
    out[atr_col] = compute_atr(high, low, close, window=atr_window)
    engineered_cols.append(atr_col)

    if use_obv:
        out["obv"] = compute_obv(close, volume)
        engineered_cols.append("obv")

    # 4. Causal log-returns for HPG, peers, and global macro factors
    if include_log_return:
        for src_col, ret_col in HPG_LOG_RETURN_SOURCE_MAP.items():
            series = out[src_col].astype(float)
            out[ret_col] = np.log(series / series.shift(1))
            engineered_cols.append(ret_col)

    out = out.replace([np.inf, -np.inf], np.nan)
    if warmup_drop:
        before_rows = len(out)
        out = out.dropna(subset=engineered_cols).reset_index(drop=True)
        logger.info(
            "Dropped %d warm-up rows; remaining clean rows: %d.",
            before_rows - len(out),
            len(out),
        )

    if out.isna().sum().sum() != 0:
        null_cols = out.columns[out.isna().any()].tolist()
        raise ValueError(f"Feature matrix still contains NaN values in columns: {null_cols}")

    numeric_vals = out.select_dtypes(include=[np.number]).to_numpy(dtype=float)
    if not np.isfinite(numeric_vals).all():
        raise ValueError("Feature matrix contains non-finite numeric values.")

    return out


def get_hpg_model_feature_columns(df: pd.DataFrame) -> list[str]:
    """Return numeric model feature column names excluding metadata, audit, and targets."""
    numeric_cols = df.select_dtypes(include=[np.number]).columns
    return [
        col
        for col in numeric_cols
        if col not in HPG_METADATA_EXCLUDED_COLS and not col.startswith("target_")
    ]


def run_feature_engineering(
    features_config_path: str | Path = "features_config.yaml",
    db_config_path: str | Path = "db_config.yaml",
    from_db: bool = False,
) -> pd.DataFrame:
    """Execute Task T2.1 end-to-end and persist ``data/processed/features.parquet``.

    Args:
        features_config_path: Path or filename of ``features_config.yaml``.
        db_config_path: Path or filename of ``db_config.yaml``.
        from_db: Whether to read directly from PostgreSQL instead of Parquet snapshot.

    Returns:
        Clean engineered feature DataFrame.
    """
    cfg = load_yaml_config(features_config_path)
    master_df = load_master_dataset(
        features_config_path=features_config_path,
        db_config_path=db_config_path,
        from_db=from_db,
    )
    features_df = build_hpg_feature_matrix(
        master_df,
        feature_cfg=cfg.get("technical_indicators", {}),
    )

    out_rel = cfg["data_universe"].get(
        "features_parquet_path",
        "data/processed/features.parquet",
    )
    out_path = resolve_project_path(out_rel)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    features_df.to_parquet(out_path, index=False, engine="pyarrow")

    model_features = get_hpg_model_feature_columns(features_df)
    summary = {
        "master_rows": len(master_df),
        "feature_rows": len(features_df),
        "warmup_rows_dropped": len(master_df) - len(features_df),
        "first_date": str(pd.to_datetime(features_df["trade_date"]).min().date()),
        "last_date": str(pd.to_datetime(features_df["trade_date"]).max().date()),
        "technical_indicator_columns": list(HPG_TECHNICAL_INDICATOR_COLS),
        "log_return_columns": list(HPG_LOG_RETURN_SOURCE_MAP.values()),
        "total_model_features": len(model_features),
        "model_feature_columns": model_features,
        "output_parquet": str(out_path),
    }
    summary_path = resolve_project_path("experiments/phase2_features_summary.json")
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    logger.info(
        "Saved Phase 2 features (%d rows, %d model features) -> %s",
        len(features_df),
        len(model_features),
        out_path,
    )
    return features_df


def build_arg_parser() -> argparse.ArgumentParser:
    """Build CLI argument parser for Phase 2 Task T2.1 feature engineering."""
    parser = argparse.ArgumentParser(
        description="Run Phase 2 Task T2.1: technical indicators & log-returns."
    )
    parser.add_argument(
        "--features-config",
        type=str,
        default="features_config.yaml",
        help="Feature YAML config filename under configs/ or path (default: features_config.yaml).",
    )
    parser.add_argument(
        "--db-config",
        type=str,
        default="db_config.yaml",
        help="Database YAML config filename under configs/ or path (default: db_config.yaml).",
    )
    parser.add_argument(
        "--from-db",
        action="store_true",
        help="Load master dataset directly from PostgreSQL view instead of Parquet snapshot.",
    )
    return parser


def main(argv: list[str] | None = None) -> None:
    """CLI entrypoint for Task T2.1 technical indicators and log-return engineering."""
    args = build_arg_parser().parse_args(argv)
    set_global_seed(GLOBAL_SEED)
    run_feature_engineering(
        features_config_path=args.features_config,
        db_config_path=args.db_config,
        from_db=args.from_db,
    )


if __name__ == "__main__":
    main()
