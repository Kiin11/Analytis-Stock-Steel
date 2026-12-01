"""Configuration and environment loading utilities."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import yaml
from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parents[2]
CONFIGS_DIR = PROJECT_ROOT / "configs"


def load_env(env_path: str | Path | None = None) -> Path | None:
    """Load environment variables from a .env file if present.

    Args:
        env_path: Optional path to .env file. Defaults to ``PROJECT_ROOT / '.env'``.

    Returns:
        Path to the loaded .env file, or ``None`` if it does not exist.
    """
    target = Path(env_path) if env_path is not None else PROJECT_ROOT / ".env"
    if target.exists():
        load_dotenv(dotenv_path=target, override=False)
        return target
    return None


def resolve_project_path(path_value: str | Path) -> Path:
    """Resolve a path relative to the repository root if it is not absolute.

    Args:
        path_value: Relative or absolute filesystem path.

    Returns:
        Resolved ``Path`` object.
    """
    path = Path(path_value)
    return path if path.is_absolute() else PROJECT_ROOT / path


def load_yaml_config(config_name_or_path: str | Path) -> dict[str, Any]:
    """Load a YAML configuration file from ``configs/`` or an explicit path.

    Args:
        config_name_or_path: Filename under ``configs/`` (e.g. ``'db_config.yaml'``)
            or a relative/absolute path to a YAML file.

    Returns:
        Parsed YAML configuration dictionary.
    """
    candidate = Path(config_name_or_path)
    if not candidate.is_absolute() and not candidate.exists():
        candidate = CONFIGS_DIR / candidate
    if not candidate.exists():
        raise FileNotFoundError(f"YAML configuration file not found: {candidate}")

    with candidate.open("r", encoding="utf-8") as handle:
        parsed = yaml.safe_load(handle)

    if not isinstance(parsed, dict):
        raise TypeError(f"Expected YAML mapping at top level in {candidate}")
    return parsed


def get_env_var(name: str, default: str | None = None) -> str | None:
    """Ensure ``.env`` is loaded and retrieve an environment variable."""
    load_env()
    return os.getenv(name, default)
