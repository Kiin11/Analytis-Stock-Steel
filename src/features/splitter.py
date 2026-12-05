"""Chronological 70/15/15 temporal split and leakage-free MinMax scaling (Task T2.3)."""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler, StandardScaler

from src.features.technical_indicators import get_hpg_model_feature_columns
from src.utils.config import load_yaml_config, resolve_project_path
from src.utils.logger import get_logger
from src.utils.seed import GLOBAL_SEED, set_global_seed

logger = get_logger(__name__)

TARGET_NEXT_CLOSE = "target_next_close"
TARGET_NEXT_RETURN = "target_next_return"
TARGET_NEXT_LOG_RETURN = "target_next_log_return"
TARGET_DIRECTION = "target_direction"


@dataclass
class TemporalSplitBundle:
    """Container for chronologically split datasets, train-fitted scalers, and targets."""

    feature_names: list[str]
    target_col: str
    scaler_X: MinMaxScaler | StandardScaler
    scaler_y: MinMaxScaler | StandardScaler

    train_df: pd.DataFrame
    val_df: pd.DataFrame
    test_df: pd.DataFrame

    X_train: np.ndarray
    X_val: np.ndarray
    X_test: np.ndarray

    y_train_scaled: np.ndarray
    y_val_scaled: np.ndarray
    y_test_scaled: np.ndarray

    y_train_raw: np.ndarray
    y_val_raw: np.ndarray
    y_test_raw: np.ndarray

    y_train_return: np.ndarray
    y_val_return: np.ndarray
    y_test_return: np.ndarray

    y_train_direction: np.ndarray
    y_val_direction: np.ndarray
    y_test_direction: np.ndarray

    metadata: dict[str, Any]


def attach_supervised_targets(
    df: pd.DataFrame,
    price_col: str = "hpg_close",
    horizon: int = 1,
    direction_threshold: float = 0.005,
) -> pd.DataFrame:
    """Attach causal forward-looking regression and directional classification targets.

    Args:
        df: Chronologically ordered feature DataFrame with ``trade_date`` and ``price_col``.
        price_col: Target price column in VND (default ``'hpg_close'``).
        horizon: Forecast horizon in trading sessions (default ``1``).
        direction_threshold: Return threshold (default ``0.005`` = +/-0.5%) for
            3-class direction labels (``+1`` up, ``-1`` down, ``0`` sideways).

    Returns:
        Copy of ``df`` with target columns appended and trailing ``horizon`` NaN rows removed.
    """
    if horizon < 1:
        raise ValueError(f"horizon must be >= 1, got {horizon}.")
    if "trade_date" not in df.columns or price_col not in df.columns:
        raise ValueError(f"DataFrame must contain 'trade_date' and '{price_col}'.")

    out = df.copy()
    out["trade_date"] = pd.to_datetime(out["trade_date"])
    if not out["trade_date"].is_monotonic_increasing or not out["trade_date"].is_unique:
        raise ValueError("trade_date must be strictly monotonically increasing and unique.")

    current_price = out[price_col].astype(float)
    future_price = current_price.shift(-horizon)
    next_return = (future_price - current_price) / current_price
    next_log_return = np.log(future_price / current_price)

    direction = np.where(
        next_return > direction_threshold,
        1,
        np.where(next_return < -direction_threshold, -1, 0),
    )

    out[TARGET_NEXT_CLOSE] = future_price
    out[TARGET_NEXT_RETURN] = next_return
    out[TARGET_NEXT_LOG_RETURN] = next_log_return
    out[TARGET_DIRECTION] = direction

    out = out.dropna(subset=[TARGET_NEXT_CLOSE, TARGET_NEXT_RETURN, TARGET_NEXT_LOG_RETURN])
    out[TARGET_DIRECTION] = out[TARGET_DIRECTION].astype(int)
    return out.reset_index(drop=True)


def _build_scaler(
    scaler_type: str,
    feature_range: tuple[float, float],
) -> MinMaxScaler | StandardScaler:
    """Instantiate an unfitted scikit-learn scaler from configuration."""
    kind = scaler_type.strip().lower()
    if kind == "minmax":
        return MinMaxScaler(feature_range=tuple(feature_range))
    if kind == "standard":
        return StandardScaler()
    raise ValueError(f"Unsupported scaler_type '{scaler_type}'. Expected 'minmax' or 'standard'.")


def temporal_train_val_test_split(
    df: pd.DataFrame,
    feature_names: list[str] | None = None,
    price_col: str = "hpg_close",
    horizon: int = 1,
    direction_threshold: float = 0.005,
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    scaler_type: str = "minmax",
    feature_range: tuple[float, float] = (0.0, 1.0),
) -> TemporalSplitBundle:
    """Perform chronological 70/15/15 split and fit scalers strictly on Train.

    Args:
        df: Clean feature DataFrame ordered by ``trade_date`` ascending.
        feature_names: Optional explicit list of feature columns. If None, uses
            :func:`get_hpg_model_feature_columns`.
        price_col: Target price column in VND (default ``'hpg_close'``).
        horizon: Forecast horizon in sessions (default ``1``).
        direction_threshold: Threshold for directional classification (default ``0.005``).
        train_ratio: Training split proportion (default ``0.70``).
        val_ratio: Validation split proportion (default ``0.15``).
        test_ratio: Test split proportion (default ``0.15``).
        scaler_type: ``'minmax'`` (default) or ``'standard'``.
        feature_range: Target bounds for ``MinMaxScaler`` (default ``(0.0, 1.0)``).

    Returns:
        :class:`TemporalSplitBundle` with scaled matrices, raw VND targets, and scalers.
    """
    if not np.isclose(train_ratio + val_ratio + test_ratio, 1.0, atol=1e-6):
        raise ValueError("train_ratio + val_ratio + test_ratio must equal 1.0.")

    supervised = attach_supervised_targets(
        df,
        price_col=price_col,
        horizon=horizon,
        direction_threshold=direction_threshold,
    )

    selected_features = (
        list(feature_names)
        if feature_names is not None
        else get_hpg_model_feature_columns(supervised)
    )
    if not selected_features:
        raise ValueError("No feature columns selected for splitting.")

    n_rows = len(supervised)
    if n_rows < 20:
        raise ValueError(f"Insufficient rows ({n_rows}) for 70/15/15 temporal split.")

    train_end = int(n_rows * train_ratio)
    val_end = int(n_rows * (train_ratio + val_ratio))

    train_df = supervised.iloc[:train_end].copy().reset_index(drop=True)
    val_df = supervised.iloc[train_end:val_end].copy().reset_index(drop=True)
    test_df = supervised.iloc[val_end:].copy().reset_index(drop=True)

    if train_df.empty or val_df.empty or test_df.empty:
        raise ValueError("One or more temporal splits are empty.")

    if not (train_df["trade_date"].max() < val_df["trade_date"].min()):
        raise AssertionError("Temporal leakage detected: max(train date) >= min(val date).")
    if not (val_df["trade_date"].max() < test_df["trade_date"].min()):
        raise AssertionError("Temporal leakage detected: max(val date) >= min(test date).")

    scaler_X = _build_scaler(scaler_type=scaler_type, feature_range=feature_range)
    scaler_y = _build_scaler(scaler_type=scaler_type, feature_range=feature_range)

    # Fit scalers ONLY on Train split to guarantee zero validation/test leakage.
    X_train = scaler_X.fit_transform(train_df[selected_features].to_numpy(dtype=float))
    X_val = scaler_X.transform(val_df[selected_features].to_numpy(dtype=float))
    X_test = scaler_X.transform(test_df[selected_features].to_numpy(dtype=float))

    y_train_raw = train_df[TARGET_NEXT_CLOSE].to_numpy(dtype=float)
    y_val_raw = val_df[TARGET_NEXT_CLOSE].to_numpy(dtype=float)
    y_test_raw = test_df[TARGET_NEXT_CLOSE].to_numpy(dtype=float)

    y_train_scaled = scaler_y.fit_transform(y_train_raw.reshape(-1, 1)).ravel()
    y_val_scaled = scaler_y.transform(y_val_raw.reshape(-1, 1)).ravel()
    y_test_scaled = scaler_y.transform(y_test_raw.reshape(-1, 1)).ravel()

    for name, arr in (
        ("X_train", X_train),
        ("X_val", X_val),
        ("X_test", X_test),
        ("y_train_scaled", y_train_scaled),
        ("y_val_scaled", y_val_scaled),
        ("y_test_scaled", y_test_scaled),
    ):
        if not np.isfinite(arr).all():
            raise ValueError(f"Non-finite values found in {name} after scaling.")

    metadata: dict[str, Any] = {
        "total_rows": n_rows,
        "train_rows": len(train_df),
        "val_rows": len(val_df),
        "test_rows": len(test_df),
        "train_ratio": float(train_ratio),
        "val_ratio": float(val_ratio),
        "test_ratio": float(test_ratio),
        "train_start": str(train_df["trade_date"].min().date()),
        "train_end": str(train_df["trade_date"].max().date()),
        "val_start": str(val_df["trade_date"].min().date()),
        "val_end": str(val_df["trade_date"].max().date()),
        "test_start": str(test_df["trade_date"].min().date()),
        "test_end": str(test_df["trade_date"].max().date()),
        "feature_count": len(selected_features),
        "target_col": TARGET_NEXT_CLOSE,
        "price_col": price_col,
        "horizon": int(horizon),
        "direction_threshold": float(direction_threshold),
        "scaler_type": scaler_type,
        "feature_range": list(feature_range),
    }

    return TemporalSplitBundle(
        feature_names=selected_features,
        target_col=TARGET_NEXT_CLOSE,
        scaler_X=scaler_X,
        scaler_y=scaler_y,
        train_df=train_df,
        val_df=val_df,
        test_df=test_df,
        X_train=X_train,
        X_val=X_val,
        X_test=X_test,
        y_train_scaled=y_train_scaled,
        y_val_scaled=y_val_scaled,
        y_test_scaled=y_test_scaled,
        y_train_raw=y_train_raw,
        y_val_raw=y_val_raw,
        y_test_raw=y_test_raw,
        y_train_return=train_df[TARGET_NEXT_RETURN].to_numpy(dtype=float),
        y_val_return=val_df[TARGET_NEXT_RETURN].to_numpy(dtype=float),
        y_test_return=test_df[TARGET_NEXT_RETURN].to_numpy(dtype=float),
        y_train_direction=train_df[TARGET_DIRECTION].to_numpy(dtype=int),
        y_val_direction=val_df[TARGET_DIRECTION].to_numpy(dtype=int),
        y_test_direction=test_df[TARGET_DIRECTION].to_numpy(dtype=int),
        metadata=metadata,
    )


def inverse_transform_target(
    scaler_y: MinMaxScaler | StandardScaler,
    y_scaled: np.ndarray,
) -> np.ndarray:
    """Inverse-transform scaled target predictions back to VND price units.

    Args:
        scaler_y: Target scaler previously fitted on Train target values.
        y_scaled: 1D or 2D array of scaled target values.

    Returns:
        1D NumPy array of prices in VND.
    """
    arr = np.asarray(y_scaled, dtype=float).reshape(-1, 1)
    return scaler_y.inverse_transform(arr).ravel()


def _build_scaled_frame(
    split_df: pd.DataFrame,
    X_scaled: np.ndarray,
    y_scaled: np.ndarray,
    feature_names: list[str],
) -> pd.DataFrame:
    """Combine trade_date, scaled features, and scaled/raw targets into a DataFrame."""
    scaled_df = pd.DataFrame(X_scaled, columns=feature_names)
    scaled_df.insert(0, "trade_date", pd.to_datetime(split_df["trade_date"]).to_numpy())
    scaled_df["target_next_close_scaled"] = y_scaled
    scaled_df[TARGET_NEXT_CLOSE] = split_df[TARGET_NEXT_CLOSE].to_numpy(dtype=float)
    scaled_df[TARGET_NEXT_RETURN] = split_df[TARGET_NEXT_RETURN].to_numpy(dtype=float)
    scaled_df[TARGET_NEXT_LOG_RETURN] = split_df[TARGET_NEXT_LOG_RETURN].to_numpy(dtype=float)
    scaled_df[TARGET_DIRECTION] = split_df[TARGET_DIRECTION].to_numpy(dtype=int)
    return scaled_df


def save_split_artifacts(
    bundle: TemporalSplitBundle,
    output_dir: str | Path = "data/processed/splits",
) -> dict[str, Path]:
    """Persist train/val/test raw & scaled splits, joblib scalers, and metadata JSON.

    Args:
        bundle: Completed :class:`TemporalSplitBundle`.
        output_dir: Directory where split artifacts are stored.

    Returns:
        Mapping of artifact names to saved file paths.
    """
    out_dir = resolve_project_path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    scaler_x_path = out_dir / "scaler_X.joblib"
    scaler_y_path = out_dir / "scaler_y.joblib"
    joblib.dump(bundle.scaler_X, scaler_x_path)
    joblib.dump(bundle.scaler_y, scaler_y_path)

    train_raw_path = out_dir / "train_raw.parquet"
    val_raw_path = out_dir / "val_raw.parquet"
    test_raw_path = out_dir / "test_raw.parquet"
    bundle.train_df.to_parquet(train_raw_path, index=False, engine="pyarrow")
    bundle.val_df.to_parquet(val_raw_path, index=False, engine="pyarrow")
    bundle.test_df.to_parquet(test_raw_path, index=False, engine="pyarrow")

    train_scaled_path = out_dir / "train_scaled.parquet"
    val_scaled_path = out_dir / "val_scaled.parquet"
    test_scaled_path = out_dir / "test_scaled.parquet"
    _build_scaled_frame(
        bundle.train_df, bundle.X_train, bundle.y_train_scaled, bundle.feature_names
    ).to_parquet(train_scaled_path, index=False, engine="pyarrow")
    _build_scaled_frame(
        bundle.val_df, bundle.X_val, bundle.y_val_scaled, bundle.feature_names
    ).to_parquet(val_scaled_path, index=False, engine="pyarrow")
    _build_scaled_frame(
        bundle.test_df, bundle.X_test, bundle.y_test_scaled, bundle.feature_names
    ).to_parquet(test_scaled_path, index=False, engine="pyarrow")

    metadata_payload = {
        **bundle.metadata,
        "feature_names": bundle.feature_names,
        "artifacts": {
            "scaler_X": str(scaler_x_path),
            "scaler_y": str(scaler_y_path),
            "train_raw": str(train_raw_path),
            "val_raw": str(val_raw_path),
            "test_raw": str(test_raw_path),
            "train_scaled": str(train_scaled_path),
            "val_scaled": str(val_scaled_path),
            "test_scaled": str(test_scaled_path),
        },
    }
    metadata_path = out_dir / "split_metadata.json"
    metadata_path.write_text(
        json.dumps(metadata_payload, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    logger.info(
        "Saved temporal splits & scalers -> %s (Train=%d, Val=%d, Test=%d)",
        out_dir,
        len(bundle.train_df),
        len(bundle.val_df),
        len(bundle.test_df),
    )

    return {
        "scaler_X": scaler_x_path,
        "scaler_y": scaler_y_path,
        "train_raw": train_raw_path,
        "val_raw": val_raw_path,
        "test_raw": test_raw_path,
        "train_scaled": train_scaled_path,
        "val_scaled": val_scaled_path,
        "test_scaled": test_scaled_path,
        "split_metadata": metadata_path,
    }


def load_split_artifacts(
    output_dir: str | Path = "data/processed/splits",
) -> dict[str, Any]:
    """Load persisted split DataFrames, scalers, and metadata from ``output_dir``."""
    out_dir = resolve_project_path(output_dir)
    metadata_path = out_dir / "split_metadata.json"
    if not metadata_path.exists():
        raise FileNotFoundError(f"Split metadata not found: {metadata_path}")

    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    return {
        "metadata": metadata,
        "scaler_X": joblib.load(out_dir / "scaler_X.joblib"),
        "scaler_y": joblib.load(out_dir / "scaler_y.joblib"),
        "train_raw": pd.read_parquet(out_dir / "train_raw.parquet"),
        "val_raw": pd.read_parquet(out_dir / "val_raw.parquet"),
        "test_raw": pd.read_parquet(out_dir / "test_raw.parquet"),
        "train_scaled": pd.read_parquet(out_dir / "train_scaled.parquet"),
        "val_scaled": pd.read_parquet(out_dir / "val_scaled.parquet"),
        "test_scaled": pd.read_parquet(out_dir / "test_scaled.parquet"),
    }


def run_temporal_split_and_scale(
    features_df: pd.DataFrame | None = None,
    features_config_path: str | Path = "features_config.yaml",
) -> TemporalSplitBundle:
    """Execute Task T2.3 end-to-end using configuration from ``features_config.yaml``."""
    cfg = load_yaml_config(features_config_path)
    split_cfg = cfg["split"]

    if features_df is None:
        feat_path = resolve_project_path(
            cfg["data_universe"].get("features_parquet_path", "data/processed/features.parquet")
        )
        if not feat_path.exists():
            raise FileNotFoundError(f"Features Parquet not found: {feat_path}")
        df = pd.read_parquet(feat_path)
    else:
        df = features_df.copy()

    feature_range_list = split_cfg.get("feature_range", [0, 1])
    bundle = temporal_train_val_test_split(
        df=df,
        price_col=str(split_cfg.get("target_price_column", "hpg_close")),
        horizon=int(split_cfg.get("forecast_horizon", 1)),
        direction_threshold=float(split_cfg.get("direction_threshold", 0.005)),
        train_ratio=float(split_cfg["train_ratio"]),
        val_ratio=float(split_cfg["val_ratio"]),
        test_ratio=float(split_cfg["test_ratio"]),
        scaler_type=str(split_cfg.get("scaler_type", "minmax")),
        feature_range=(float(feature_range_list[0]), float(feature_range_list[1])),
    )
    save_split_artifacts(
        bundle,
        output_dir=split_cfg.get("output_dir", "data/processed/splits"),
    )
    return bundle


def build_arg_parser() -> argparse.ArgumentParser:
    """Build CLI argument parser for Phase 2 Task T2.3 temporal splitting and scaling."""
    parser = argparse.ArgumentParser(
        description="Run Phase 2 Task T2.3: chronological 70/15/15 split & Train-only scaling."
    )
    parser.add_argument(
        "--features-config",
        type=str,
        default="features_config.yaml",
        help="Feature YAML config filename under configs/ or path (default: features_config.yaml).",
    )
    return parser


def main(argv: list[str] | None = None) -> None:
    """CLI entrypoint for Task T2.3 chronological split and scaling."""
    args = build_arg_parser().parse_args(argv)
    set_global_seed(GLOBAL_SEED)
    run_temporal_split_and_scale(features_config_path=args.features_config)


if __name__ == "__main__":
    main()
