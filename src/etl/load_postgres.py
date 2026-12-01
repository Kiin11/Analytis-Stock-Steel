"""Idempotent PostgreSQL loader for standardized raw equity and macro CSV files."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd
from sqlalchemy import text

from src.utils.config import load_yaml_config, resolve_project_path
from src.utils.db import get_engine, log_etl_run, upsert_equities, upsert_macro
from src.utils.logger import get_logger

logger = get_logger(__name__)

SCRIPT_NAME = "src.etl.load_postgres"


def _validate_equity_csv(df: pd.DataFrame, file_path: Path) -> pd.DataFrame:
    """Validate equity DataFrame against ``market_equity_daily`` constraints."""
    work = df.copy()
    work["ticker"] = work["ticker"].astype(str).str.strip().str.upper()
    work["trade_date"] = pd.to_datetime(work["trade_date"]).dt.date

    if work["adj_close_price"].isna().any() or (work["adj_close_price"] <= 0).any():
        raise ValueError(f"Invalid non-positive or null adj_close_price in {file_path}")
    for col in ("open_price", "high_price", "low_price", "close_price"):
        non_null = work[col].dropna()
        if (non_null <= 0).any():
            raise ValueError(f"Invalid non-positive {col} in {file_path}")

    ohlc_ok = work[["high_price", "low_price"]].notna().all(axis=1)
    if (work.loc[ohlc_ok, "high_price"] < work.loc[ohlc_ok, "low_price"]).any():
        raise ValueError(f"Found high_price < low_price in {file_path}")
    if (work["volume"].fillna(0) < 0).any() or (work["turnover"].fillna(0) < 0).any():
        raise ValueError(f"Found negative volume or turnover in {file_path}")

    work = work.drop_duplicates(subset=["ticker", "trade_date"], keep="last")
    return work


def _validate_macro_csv(df: pd.DataFrame, file_path: Path) -> pd.DataFrame:
    """Validate macro DataFrame against ``global_macro_daily`` constraints."""
    work = df.copy()
    work["factor_code"] = work["factor_code"].astype(str).str.strip().str.upper()
    work["trade_date"] = pd.to_datetime(work["trade_date"]).dt.date

    if work["price_value"].isna().any() or (work["price_value"] <= 0).any():
        raise ValueError(f"Invalid non-positive or null price_value in {file_path}")

    work = work.drop_duplicates(subset=["factor_code", "trade_date"], keep="last")
    return work


def load_all_raw_to_postgres(
    db_config_path: str = "db_config.yaml",
    features_config_path: str = "features_config.yaml",
) -> dict[str, Any]:
    """Load all raw CSVs from ``data/raw/`` into PostgreSQL idempotently.

    Args:
        db_config_path: Path or filename of database YAML config.
        features_config_path: Path or filename of features YAML config.

    Returns:
        Summary dictionary with per-asset upserted counts and current table counts.
    """
    db_cfg = load_yaml_config(db_config_path)
    feat_cfg = load_yaml_config(features_config_path)

    raw_dir = resolve_project_path(feat_cfg["data_universe"].get("raw_dir", "data/raw"))
    chunk_size = int(db_cfg.get("etl", {}).get("upsert_chunk_size", 1000))
    equities_table = db_cfg["schema"]["equities_table"]
    macro_table = db_cfg["schema"]["macro_table"]

    engine = get_engine()
    summary: dict[str, Any] = {"equities": {}, "macro": {}, "db_counts": {}}

    equity_files = sorted(raw_dir.glob("equity_*.csv"))
    if not equity_files:
        raise FileNotFoundError(f"No equity_*.csv files found in {raw_dir}")

    for path in equity_files:
        raw_df = pd.read_csv(path)
        clean_df = _validate_equity_csv(raw_df, path)
        ticker = str(clean_df["ticker"].iloc[0])
        try:
            count = upsert_equities(engine, clean_df, chunk_size=chunk_size)
            log_etl_run(
                engine=engine,
                script_name=SCRIPT_NAME,
                target_table=equities_table,
                asset_code=ticker,
                rows_upserted=count,
                min_trade_date=clean_df["trade_date"].min(),
                max_trade_date=clean_df["trade_date"].max(),
                status="SUCCESS",
            )
            summary["equities"][ticker] = count
        except Exception as exc:
            log_etl_run(
                engine=engine,
                script_name=SCRIPT_NAME,
                target_table=equities_table,
                asset_code=ticker,
                rows_upserted=0,
                min_trade_date=clean_df["trade_date"].min(),
                max_trade_date=clean_df["trade_date"].max(),
                status="FAILED",
                error_message=str(exc),
            )
            raise

    macro_files = sorted(raw_dir.glob("macro_*.csv"))
    if not macro_files:
        raise FileNotFoundError(f"No macro_*.csv files found in {raw_dir}")

    for path in macro_files:
        raw_df = pd.read_csv(path)
        clean_df = _validate_macro_csv(raw_df, path)
        factor_code = str(clean_df["factor_code"].iloc[0])
        try:
            count = upsert_macro(engine, clean_df, chunk_size=chunk_size)
            log_etl_run(
                engine=engine,
                script_name=SCRIPT_NAME,
                target_table=macro_table,
                asset_code=factor_code,
                rows_upserted=count,
                min_trade_date=clean_df["trade_date"].min(),
                max_trade_date=clean_df["trade_date"].max(),
                status="SUCCESS",
            )
            summary["macro"][factor_code] = count
        except Exception as exc:
            log_etl_run(
                engine=engine,
                script_name=SCRIPT_NAME,
                target_table=macro_table,
                asset_code=factor_code,
                rows_upserted=0,
                min_trade_date=clean_df["trade_date"].min(),
                max_trade_date=clean_df["trade_date"].max(),
                status="FAILED",
                error_message=str(exc),
            )
            raise

    with engine.connect() as conn:
        eq_counts = conn.execute(
            text(f"SELECT ticker, COUNT(*) FROM {equities_table} GROUP BY ticker ORDER BY ticker;")
        ).fetchall()
        mac_counts = conn.execute(
            text(
                f"SELECT factor_code, COUNT(*) FROM {macro_table} "
                "GROUP BY factor_code ORDER BY factor_code;"
            )
        ).fetchall()

    summary["db_counts"] = {
        "equities": {row[0]: int(row[1]) for row in eq_counts},
        "macro": {row[0]: int(row[1]) for row in mac_counts},
    }
    logger.info("PostgreSQL load complete. DB counts: %s", summary["db_counts"])
    return summary


if __name__ == "__main__":
    load_all_raw_to_postgres()
