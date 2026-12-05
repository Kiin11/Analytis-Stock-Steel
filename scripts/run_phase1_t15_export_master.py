"""Standalone CLI runner for Phase 1 Task T1.5: deploy Master View & export Parquet."""

from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.etl.export_master import main

if __name__ == "__main__":
    main()
