"""PostgreSQL connection, SQL execution, and idempotent bulk upsert utilities."""

from __future__ import annotations

import datetime as dt
import os
from pathlib import Path
from typing import Any

import pandas as pd
import psycopg2
from psycopg2 import sql as psql
from psycopg2.extras import execute_values
from sqlalchemy import create_engine
from sqlalchemy.engine import Engine, make_url

from src.utils.config import load_env, load_yaml_config, resolve_project_path
from src.utils.logger import get_logger

logger = get_logger(__name__)


def get_database_url(db_config_path: str | Path = "db_config.yaml") -> str:
    """Build or read the PostgreSQL SQLAlchemy connection URL from environment variables.

    Args:
        db_config_path: Name or path of database YAML configuration.

    Returns:
        SQLAlchemy-compatible PostgreSQL connection string.
    """
    load_env()
    cfg = load_yaml_config(db_config_path)
    db_cfg = cfg.get("database", {})

    url_env = db_cfg.get("url_env_var", "DATABASE_URL")
    explicit_url = os.getenv(url_env)
    if explicit_url:
        return explicit_url

    host = os.getenv(db_cfg.get("host_env_var", "PGHOST"), "localhost")
    port = os.getenv(db_cfg.get("port_env_var", "PGPORT"), "5432")
    user = os.getenv(db_cfg.get("user_env_var", "PGUSER"), "postgres")
    password = os.getenv(db_cfg.get("password_env_var", "PGPASSWORD"), "")
    dbname = os.getenv(
        db_cfg.get("name_env_var", "PGDATABASE"),
        db_cfg.get("default_db_name", "hpg_thesis_dw"),
    )

    auth = f"{user}:{password}" if password else user
    return f"postgresql+psycopg2://{auth}@{host}:{port}/{dbname}"


def get_engine(db_url: str | None = None) -> Engine:
    """Create a SQLAlchemy Engine for PostgreSQL.

    Args:
        db_url: Optional explicit URL; defaults to :func:`get_database_url`.

    Returns:
        Configured SQLAlchemy ``Engine``.
    """
    target_url = db_url or get_database_url()
    return create_engine(target_url, future=True, pool_pre_ping=True)


def ensure_database_exists(
    db_url: str | None = None,
    maintenance_db: str = "postgres",
) -> bool:
    """Create the target PostgreSQL database if it does not already exist.

    Connects to ``maintenance_db`` on the same PostgreSQL server with autocommit
    enabled and runs ``CREATE DATABASE`` when the target database is missing.

    Args:
        db_url: Optional explicit SQLAlchemy URL; defaults to :func:`get_database_url`.
        maintenance_db: Existing maintenance database used for the admin connection.

    Returns:
        ``True`` if the database was created, ``False`` if it already existed.
    """
    target_url = make_url(db_url or get_database_url())
    target_db = target_url.database
    if not target_db or target_db == maintenance_db:
        return False

    admin_url = target_url.set(database=maintenance_db)
    admin_engine = create_engine(admin_url, future=True, isolation_level="AUTOCOMMIT")
    try:
        with admin_engine.connect() as conn:
            driver_conn = conn.connection.driver_connection
            with driver_conn.cursor() as cur:
                cur.execute(
                    "SELECT 1 FROM pg_database WHERE datname = %s;",
                    (target_db,),
                )
                if cur.fetchone() is not None:
                    logger.info("PostgreSQL database '%s' already exists.", target_db)
                    return False

                cur.execute(
                    psql.SQL("CREATE DATABASE {}").format(psql.Identifier(target_db))
                )
                logger.info("Created PostgreSQL database '%s'.", target_db)
                return True
    finally:
        admin_engine.dispose()


def execute_sql_file(engine: Engine, sql_path: str | Path) -> None:
    """Execute a SQL DDL/view script file within a raw psycopg2 connection.

    Args:
        engine: Active SQLAlchemy Engine connected to PostgreSQL.
        sql_path: Path to the ``.sql`` file.
    """
    resolved = resolve_project_path(sql_path)
    if not resolved.exists():
        raise FileNotFoundError(f"SQL file not found: {resolved}")

    sql_text = resolved.read_text(encoding="utf-8")
    raw_conn = engine.raw_connection()
    try:
        with raw_conn.cursor() as cur:
            cur.execute(sql_text)
        raw_conn.commit()
        logger.info("Executed SQL file successfully: %s", resolved)
    except Exception:
        raw_conn.rollback()
        logger.exception("Failed executing SQL file: %s", resolved)
        raise
    finally:
        raw_conn.close()


def _to_native_or_none(value: Any) -> Any:
    """Convert pandas/numpy scalars or NA values into native Python types or None."""
    if value is None or pd.isna(value):
        return None
    if isinstance(value, pd.Timestamp):
        return value.date()
    if hasattr(value, "item"):
        return value.item()
    return value


def upsert_equities(
    engine: Engine,
    df: pd.DataFrame,
    chunk_size: int = 1000,
) -> int:
    """Idempotently upsert daily equity OHLCV records into ``market_equity_daily``.

    Args:
        engine: SQLAlchemy PostgreSQL Engine.
        df: DataFrame with columns ``ticker``, ``trade_date``, ``open_price``,
            ``high_price``, ``low_price``, ``close_price``, ``adj_close_price``,
            ``volume``, ``turnover``, ``data_source``.
        chunk_size: Number of rows per batch insert.

    Returns:
        Total number of rows processed in the upsert statement.
    """
    required_cols = [
        "ticker",
        "trade_date",
        "open_price",
        "high_price",
        "low_price",
        "close_price",
        "adj_close_price",
        "volume",
        "turnover",
        "data_source",
    ]
    missing = [col for col in required_cols if col not in df.columns]
    if missing:
        raise ValueError(f"Equities DataFrame missing required columns: {missing}")
    if df.empty:
        return 0

    work = df[required_cols].copy()
    work["ticker"] = work["ticker"].astype(str).str.strip().str.upper()
    work["trade_date"] = pd.to_datetime(work["trade_date"]).dt.date
    work = work.drop_duplicates(subset=["ticker", "trade_date"], keep="last")

    rows = [
        tuple(_to_native_or_none(val) for val in row)
        for row in work.itertuples(index=False, name=None)
    ]

    sql = """
        INSERT INTO market_equity_daily (
            ticker, trade_date, open_price, high_price, low_price,
            close_price, adj_close_price, volume, turnover, data_source
        ) VALUES %s
        ON CONFLICT (ticker, trade_date) DO UPDATE SET
            open_price      = EXCLUDED.open_price,
            high_price      = EXCLUDED.high_price,
            low_price       = EXCLUDED.low_price,
            close_price     = EXCLUDED.close_price,
            adj_close_price = EXCLUDED.adj_close_price,
            volume          = EXCLUDED.volume,
            turnover        = EXCLUDED.turnover,
            data_source     = EXCLUDED.data_source;
    """

    raw_conn = engine.raw_connection()
    try:
        with raw_conn.cursor() as cur:
            execute_values(cur, sql, rows, page_size=chunk_size)
        raw_conn.commit()
    except Exception:
        raw_conn.rollback()
        logger.exception("Failed upserting %d equity rows.", len(rows))
        raise
    finally:
        raw_conn.close()

    logger.info("Upserted %d equity rows into market_equity_daily.", len(rows))
    return len(rows)


def upsert_macro(
    engine: Engine,
    df: pd.DataFrame,
    chunk_size: int = 1000,
) -> int:
    """Idempotently upsert daily macro/commodity rows into ``global_macro_daily``.

    Args:
        engine: SQLAlchemy PostgreSQL Engine.
        df: DataFrame with columns ``factor_code``, ``trade_date``, ``price_value``,
            ``currency_unit``, ``data_source``.
        chunk_size: Number of rows per batch insert.

    Returns:
        Total number of rows processed in the upsert statement.
    """
    required_cols = [
        "factor_code",
        "trade_date",
        "price_value",
        "currency_unit",
        "data_source",
    ]
    missing = [col for col in required_cols if col not in df.columns]
    if missing:
        raise ValueError(f"Macro DataFrame missing required columns: {missing}")
    if df.empty:
        return 0

    work = df[required_cols].copy()
    work["factor_code"] = work["factor_code"].astype(str).str.strip().str.upper()
    work["trade_date"] = pd.to_datetime(work["trade_date"]).dt.date
    work = work.drop_duplicates(subset=["factor_code", "trade_date"], keep="last")

    rows = [
        tuple(_to_native_or_none(val) for val in row)
        for row in work.itertuples(index=False, name=None)
    ]

    sql = """
        INSERT INTO global_macro_daily (
            factor_code, trade_date, price_value, currency_unit, data_source
        ) VALUES %s
        ON CONFLICT (factor_code, trade_date) DO UPDATE SET
            price_value   = EXCLUDED.price_value,
            currency_unit = EXCLUDED.currency_unit,
            data_source   = EXCLUDED.data_source;
    """

    raw_conn = engine.raw_connection()
    try:
        with raw_conn.cursor() as cur:
            execute_values(cur, sql, rows, page_size=chunk_size)
        raw_conn.commit()
    except Exception:
        raw_conn.rollback()
        logger.exception("Failed upserting %d macro rows.", len(rows))
        raise
    finally:
        raw_conn.close()

    logger.info("Upserted %d macro rows into global_macro_daily.", len(rows))
    return len(rows)


def log_etl_run(
    engine: Engine,
    script_name: str,
    target_table: str,
    asset_code: str,
    rows_upserted: int,
    min_trade_date: dt.date | str | None,
    max_trade_date: dt.date | str | None,
    status: str,
    error_message: str | None = None,
) -> None:
    """Insert an audit record into ``etl_ingestion_log``.

    Args:
        engine: SQLAlchemy PostgreSQL Engine.
        script_name: Calling script/module identifier.
        target_table: Target table name.
        asset_code: Ticker or macro factor code.
        rows_upserted: Number of rows upserted.
        min_trade_date: Earliest date in the batch.
        max_trade_date: Latest date in the batch.
        status: One of ``'SUCCESS'``, ``'FAILED'``, or ``'PARTIAL'``.
        error_message: Optional error trace if failed.
    """
    sql = """
        INSERT INTO etl_ingestion_log (
            script_name, target_table, asset_code, rows_upserted,
            min_trade_date, max_trade_date, status, error_message
        ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s);
    """
    min_d = pd.to_datetime(min_trade_date).date() if min_trade_date is not None else None
    max_d = pd.to_datetime(max_trade_date).date() if max_trade_date is not None else None

    raw_conn = engine.raw_connection()
    try:
        with raw_conn.cursor() as cur:
            cur.execute(
                sql,
                (
                    script_name,
                    target_table,
                    asset_code.upper(),
                    int(rows_upserted),
                    min_d,
                    max_d,
                    status,
                    error_message,
                ),
            )
        raw_conn.commit()
    except psycopg2.Error:
        raw_conn.rollback()
        logger.exception("Failed writing audit log for %s", asset_code)
    finally:
        raw_conn.close()
