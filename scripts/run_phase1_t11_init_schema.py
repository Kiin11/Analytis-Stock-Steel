"""Standalone CLI runner for Phase 1 Task T1.1: initialize PostgreSQL DW schema."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.utils.config import load_yaml_config
from src.utils.db import (
    ensure_database_exists,
    execute_sql_file,
    get_database_url,
    get_engine,
)
from src.utils.logger import get_logger
from src.utils.seed import GLOBAL_SEED, set_global_seed

logger = get_logger(__name__)


def build_arg_parser() -> argparse.ArgumentParser:
    """Build CLI argument parser for Phase 1 Task T1.1 schema initialization."""
    parser = argparse.ArgumentParser(
        description="Run Phase 1 Task T1.1: execute sql/01_init_schema.sql in PostgreSQL."
    )
    parser.add_argument(
        "--db-config",
        type=str,
        default="db_config.yaml",
        help="Database YAML config filename under configs/ or path (default: db_config.yaml).",
    )
    return parser


def main(argv: list[str] | None = None) -> None:
    """CLI entrypoint for Task T1.1 PostgreSQL schema initialization."""
    args = build_arg_parser().parse_args(argv)
    set_global_seed(GLOBAL_SEED)

    db_cfg = load_yaml_config(args.db_config)
    sql_init_file = db_cfg["etl"]["sql_init_file"]
    db_url = get_database_url(args.db_config)
    ensure_database_exists(db_url)
    engine = get_engine(db_url)
    execute_sql_file(engine, sql_init_file)
    logger.info("Task T1.1 completed: initialized PostgreSQL schema from %s.", sql_init_file)


if __name__ == "__main__":
    main()
