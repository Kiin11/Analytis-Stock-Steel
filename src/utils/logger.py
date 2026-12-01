"""Structured project logging utility writing to console and experiments/run.log."""

from __future__ import annotations

import logging
from pathlib import Path

from src.utils.config import PROJECT_ROOT

DEFAULT_LOG_FILE = PROJECT_ROOT / "experiments" / "run.log"
_LOG_FORMAT = "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s"
_DATE_FORMAT = "%Y-%m-%d %H:%M:%S"


def get_logger(
    name: str,
    level: int = logging.INFO,
    log_file: Path | None = None,
) -> logging.Logger:
    """Return a configured logger with console and file handlers.

    Args:
        name: Logger name, typically ``__name__``.
        level: Logging threshold (default ``logging.INFO``).
        log_file: Optional path to log file. Defaults to ``experiments/run.log``.

    Returns:
        Configured ``logging.Logger`` instance without duplicate handlers.
    """
    logger = logging.getLogger(name)
    logger.setLevel(level)
    logger.propagate = False

    if logger.handlers:
        return logger

    formatter = logging.Formatter(fmt=_LOG_FORMAT, datefmt=_DATE_FORMAT)

    stream_handler = logging.StreamHandler()
    stream_handler.setLevel(level)
    stream_handler.setFormatter(formatter)
    logger.addHandler(stream_handler)

    target_file = log_file if log_file is not None else DEFAULT_LOG_FILE
    target_file.parent.mkdir(parents=True, exist_ok=True)
    file_handler = logging.FileHandler(target_file, mode="a", encoding="utf-8")
    file_handler.setLevel(level)
    file_handler.setFormatter(formatter)
    logger.addHandler(file_handler)

    return logger
