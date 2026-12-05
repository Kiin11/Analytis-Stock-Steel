"""Export HPG Master View from PostgreSQL to Parquet and verify zero look-ahead bias."""

from __future__ import annotations

import argparse
import json
from typing import Any

import pandas as pd
from sqlalchemy import text

from src.utils.config import load_yaml_config, resolve_project_path
from src.utils.db import execute_sql_file, get_engine
from src.utils.logger import get_logger
from src.utils.seed import GLOBAL_SEED, set_global_seed

logger = get_logger(__name__)


def deploy_master_views(db_config_path: str = "db_config.yaml") -> None:
    """Execute ``sql/02_create_master_view.sql`` to deploy master views and audit functions."""
    cfg = load_yaml_config(db_config_path)
    sql_file = cfg["etl"]["sql_master_view_file"]
    engine = get_engine()
    execute_sql_file(engine, sql_file)


def export_master_dataset(db_config_path: str = "db_config.yaml") -> dict[str, Any]:
    """Query ``vw_hpg_master_daily``, verify LOCF/lag invariants, and save Parquet + audit JSON.

    Args:
        db_config_path: Path or filename of database YAML config.

    Returns:
        Audit summary dictionary with row counts, staleness stats, and output file paths.
    """
    cfg = load_yaml_config(db_config_path)
    master_view = cfg["schema"]["master_view"]
    audit_view = cfg["schema"]["quality_audit_view"]
    parquet_path = resolve_project_path(cfg["etl"]["master_parquet_path"])
    audit_path = resolve_project_path(cfg["etl"]["audit_report_path"])

    engine = get_engine()
    with engine.connect() as conn:
        df = pd.read_sql(
            text(f"SELECT * FROM {master_view} ORDER BY trade_date ASC;"),
            conn,
        )
        audit_df = pd.read_sql(text(f"SELECT * FROM {audit_view};"), conn)
        hpg_count = int(
            conn.execute(
                text("SELECT COUNT(*) FROM market_equity_daily WHERE ticker = 'HPG';")
            ).scalar_one()
        )

    if len(df) != hpg_count:
        raise AssertionError(
            f"Master view row count ({len(df)}) does not match HPG session count ({hpg_count})."
        )

    # Zero look-ahead invariants
    if (df["dxy_lag_days"] < 1).any():
        raise AssertionError("Look-ahead violation: found dxy_lag_days < 1.")
    if (df["iron_ore_lag_days"] < 0).any() or (df["hrc_steel_lag_days"] < 0).any():
        raise AssertionError("Look-ahead violation: found negative commodity lag days.")

    required_non_null = [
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
    null_counts = {col: int(df[col].isna().sum()) for col in required_non_null}
    if any(v > 0 for v in null_counts.values()):
        raise AssertionError(f"Unexpected NULLs after LOCF alignment: {null_counts}")

    df["trade_date"] = pd.to_datetime(df["trade_date"])

    parquet_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(parquet_path, index=False, engine="pyarrow")
    logger.info("Exported master dataset (%d rows) -> %s", len(df), parquet_path)

    audit_summary: dict[str, Any] = {
        "master_rows": len(df),
        "hpg_rows": hpg_count,
        "complete_rows": int(df["is_complete_row"].sum()),
        "first_date": str(df["trade_date"].min().date()),
        "last_date": str(df["trade_date"].max().date()),
        "dxy_lag_days": {
            "min": int(df["dxy_lag_days"].min()),
            "max": int(df["dxy_lag_days"].max()),
            "median": float(df["dxy_lag_days"].median()),
        },
        "iron_ore_lag_days": {
            "min": int(df["iron_ore_lag_days"].min()),
            "max": int(df["iron_ore_lag_days"].max()),
        },
        "hrc_steel_lag_days": {
            "min": int(df["hrc_steel_lag_days"].min()),
            "max": int(df["hrc_steel_lag_days"].max()),
        },
        "null_counts_required": null_counts,
        "parquet_path": str(parquet_path),
        "asset_audit": audit_df.assign(
            first_date=audit_df["first_date"].astype(str),
            last_date=audit_df["last_date"].astype(str),
        ).to_dict(orient="records"),
    }

    audit_path.parent.mkdir(parents=True, exist_ok=True)
    audit_path.write_text(
        json.dumps(audit_summary, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    logger.info("Saved Phase 1 data audit -> %s", audit_path)
    return audit_summary


def build_arg_parser() -> argparse.ArgumentParser:
    """Build CLI argument parser for Phase 1 Task T1.5 master view deployment & export."""
    parser = argparse.ArgumentParser(
        description=(
            "Run Phase 1 Task T1.5: deploy PostgreSQL Master View (LOCF) "
            "and export master_dataset.parquet + audit JSON."
        )
    )
    parser.add_argument(
        "--db-config",
        type=str,
        default="db_config.yaml",
        help="Database YAML config filename under configs/ or path (default: db_config.yaml).",
    )
    parser.add_argument(
        "--task",
        type=str,
        choices=["all", "deploy_views", "export"],
        default="all",
        help="Subtask to run: 'all', 'deploy_views', or 'export' (default: all).",
    )
    return parser


def main(argv: list[str] | None = None) -> None:
    """CLI entrypoint for Task T1.5 master view deployment and Parquet export."""
    args = build_arg_parser().parse_args(argv)
    set_global_seed(GLOBAL_SEED)

    if args.task in ("all", "deploy_views"):
        deploy_master_views(db_config_path=args.db_config)
    if args.task in ("all", "export"):
        audit = export_master_dataset(db_config_path=args.db_config)
        logger.info(
            "Task T1.5 export completed: %d master rows (%s -> %s).",
            audit["master_rows"],
            audit["first_date"],
            audit["last_date"],
        )


if __name__ == "__main__":
    main()
