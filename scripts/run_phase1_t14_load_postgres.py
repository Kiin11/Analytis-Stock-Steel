"""Standalone CLI runner for Phase 1 Task T1.4: load raw CSVs idempotently into PostgreSQL."""

from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.etl.load_postgres import main

if __name__ == "__main__":
    main()
