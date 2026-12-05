"""Causal sliding-window WT and VMD signal decomposition with caching (Task T2.4)."""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import time
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pywt
import seaborn as sns
from vmdpy import VMD

from src.utils.config import load_yaml_config, resolve_project_path
from src.utils.logger import get_logger
from src.utils.seed import GLOBAL_SEED, set_global_seed

logger = get_logger(__name__)


@dataclass
class DecomposedSplitDataset:
    """Container for sliding-window decomposed tensors aligned across Train/Val/Test."""

    method: str
    window_size: int
    n_modes: int
    config_hash: str

    X_train: np.ndarray
    X_val: np.ndarray
    X_test: np.ndarray

    train_dates: np.ndarray
    val_dates: np.ndarray
    test_dates: np.ndarray

    y_train_scaled: np.ndarray
    y_val_scaled: np.ndarray
    y_test_scaled: np.ndarray

    y_train_raw: np.ndarray
    y_val_raw: np.ndarray
    y_test_raw: np.ndarray

    metadata: dict[str, Any]


def _validate_window_1d(window: np.ndarray) -> np.ndarray:
    """Validate and coerce a single causal window to a writable finite 1D float64 array."""
    arr = np.array(window, dtype=np.float64, copy=True)
    if arr.ndim != 1:
        raise ValueError(f"Expected 1D window array, got shape {arr.shape}.")
    if len(arr) < 4:
        raise ValueError(f"Window length must be >= 4, got {len(arr)}.")
    if not np.isfinite(arr).all():
        raise ValueError("Window contains NaN or infinite values.")
    return arr


def decompose_window_wt(
    window: np.ndarray,
    wavelet: str = "db4",
    level: int = 2,
    mode: str = "symmetric",
) -> np.ndarray:
    """Decompose a single past window ``[t - L + 1, t]`` using Discrete Wavelet Transform.

    Reconstructs each sub-band ``[CA_J, CD_J, ..., CD_1]`` independently back to length
    ``L`` so that columns sum to the original window signal with zero future look-ahead.

    Args:
        window: 1D array of length ``L`` containing historical values up to ``t``.
        wavelet: PyWavelets wavelet family name (default ``'db4'``).
        level: Decomposition depth ``J`` (default ``2`` -> 3 sub-bands).
        mode: Boundary signal extension mode (default ``'symmetric'``).

    Returns:
        Array of shape ``(L, level + 1)`` containing ``[CA_J, CD_J, ..., CD_1]``.
    """
    w = _validate_window_1d(window)
    win_len = len(w)
    if level < 1:
        raise ValueError(f"Wavelet level must be >= 1, got {level}.")

    # Scoped suppression of expected short-window boundary warnings (e.g., L=10 with db4 level=2).
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        coeffs = pywt.wavedec(w, wavelet=wavelet, level=level, mode=mode)
        components = np.empty((win_len, len(coeffs)), dtype=np.float64)
        for idx in range(len(coeffs)):
            masked = [np.zeros_like(c) for c in coeffs]
            masked[idx] = coeffs[idx]
            reconstructed = pywt.waverec(masked, wavelet=wavelet, mode=mode)
            components[:, idx] = reconstructed[:win_len]

    if not np.isfinite(components).all():
        raise ValueError("Non-finite values produced during WT window decomposition.")
    return components


def decompose_window_vmd(
    window: np.ndarray,
    k_modes: int = 4,
    alpha: float = 2000.0,
    tau: float = 0.0,
    dc: int = 0,
    init: int = 1,
    tol: float = 1e-7,
) -> np.ndarray:
    """Decompose a single past window ``[t - L + 1, t]`` using Variational Mode Decomposition.

    Modes are sorted ascending by their final center frequency so Mode 0 always tracks
    the lowest-frequency trend component and Mode ``k_modes - 1`` the highest-frequency noise.

    Args:
        window: 1D array of length ``L`` containing historical values up to ``t``.
        k_modes: Number of Intrinsic Mode Functions (IMFs) to extract.
        alpha: Moderate bandwidth constraint parameter.
        tau: Noise-tolerance (dual ascent time-step).
        dc: Whether to fix Mode 0 center frequency at DC (``0`` or ``1``).
        init: Initialization scheme for center frequencies (``1`` = uniform).
        tol: Convergence tolerance criterion.

    Returns:
        Array of shape ``(L, k_modes)`` ordered from lowest to highest frequency.
    """
    w = _validate_window_1d(window)
    win_len = len(w)
    if k_modes < 1:
        raise ValueError(f"k_modes must be >= 1, got {k_modes}.")

    if np.ptp(w) < 1e-12:
        out = np.zeros((win_len, k_modes), dtype=np.float64)
        out[:, 0] = w
        return out

    # VMD expects even-length input; left-pad 1 sample from the past edge if L is odd.
    work = np.concatenate(([w[0]], w)) if (win_len % 2 == 1) else w

    u, _, omega = VMD(work, float(alpha), float(tau), int(k_modes), int(dc), int(init), float(tol))
    order = np.argsort(omega[-1, :])
    u_sorted = u[order, :]
    modes = u_sorted[:, -win_len:].T.astype(np.float64, copy=False)

    if modes.shape != (win_len, k_modes):
        raise ValueError(f"Unexpected VMD shape {modes.shape}, expected {(win_len, k_modes)}.")
    if not np.isfinite(modes).all():
        raise ValueError("Non-finite values produced during VMD window decomposition.")
    return modes


def compute_decomposition_hash(params: dict[str, Any]) -> str:
    """Compute a deterministic 12-char SHA-256 hex digest for cache keying."""
    canonical = json.dumps(params, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:12]


def _decompose_single_window(
    window: np.ndarray,
    method: str,
    method_params: dict[str, Any],
) -> np.ndarray:
    """Dispatch single-window decomposition by method name ('wt' or 'vmd')."""
    kind = method.strip().lower()
    if kind == "wt":
        return decompose_window_wt(
            window,
            wavelet=str(method_params.get("wavelet", "db4")),
            level=int(method_params.get("level", 2)),
            mode=str(method_params.get("mode", "symmetric")),
        )
    if kind == "vmd":
        return decompose_window_vmd(
            window,
            k_modes=int(method_params.get("k_modes", 4)),
            alpha=float(method_params.get("alpha", 2000.0)),
            tau=float(method_params.get("tau", 0.0)),
            dc=int(method_params.get("dc", 0)),
            init=int(method_params.get("init", 1)),
            tol=float(method_params.get("tol", 1e-7)),
        )
    raise ValueError(f"Unsupported decomposition method '{method}'. Expected 'wt' or 'vmd'.")


def build_sliding_window_decomposition(
    series: np.ndarray,
    train_end: int,
    val_end: int,
    window_size: int,
    method: str,
    method_params: dict[str, Any],
    dates: np.ndarray | None = None,
    y_scaled: np.ndarray | None = None,
    y_raw: np.ndarray | None = None,
    config_hash: str | None = None,
) -> tuple[DecomposedSplitDataset, dict[str, float]]:
    """Run strictly causal sliding-window decomposition across Train, Val, and Test splits.

    For each anchor index ``t``, only the historical window ``series[t - L + 1 : t + 1]``
    is passed to WT/VMD so no future information ever enters any window.

    Args:
        series: 1D chronologically ordered price series (length ``N``).
        train_end: Exclusive end index of the Train split.
        val_end: Exclusive end index of the Validation split.
        window_size: Look-back window length ``L``.
        method: ``'wt'`` or ``'vmd'``.
        method_params: Dictionary of WT or VMD parameters from ``models_config.yaml``.
        dates: Optional 1D array of anchor dates (length ``N``).
        y_scaled: Optional 1D array of scaled targets (length ``N``).
        y_raw: Optional 1D array of VND targets (length ``N``).
        config_hash: Optional precomputed config hash.

    Returns:
        Tuple of ``(DecomposedSplitDataset, quality_metrics_dict)``.
    """
    arr = np.asarray(series, dtype=np.float64)
    if arr.ndim != 1:
        raise ValueError(f"Expected 1D series, got shape {arr.shape}.")
    if not np.isfinite(arr).all():
        raise ValueError("Input series contains NaN or infinite values.")

    n_total = len(arr)
    if not (4 <= window_size <= train_end < val_end < n_total):
        raise ValueError(
            f"Invalid split/window bounds: L={window_size}, train_end={train_end}, "
            f"val_end={val_end}, total={n_total}."
        )

    dates_arr = (
        np.asarray(dates, dtype=str)
        if dates is not None
        else np.array([str(i) for i in range(n_total)], dtype=str)
    )
    y_s = (
        np.asarray(y_scaled, dtype=np.float64)
        if y_scaled is not None
        else np.zeros(n_total, dtype=np.float64)
    )
    y_r = (
        np.asarray(y_raw, dtype=np.float64)
        if y_raw is not None
        else np.zeros(n_total, dtype=np.float64)
    )

    kind = method.strip().lower()
    n_modes = (
        int(method_params.get("level", 2)) + 1
        if kind == "wt"
        else int(method_params.get("k_modes", 4))
    )

    train_indices = list(range(window_size - 1, train_end))
    val_indices = list(range(train_end, val_end))
    test_indices = list(range(val_end, n_total))

    def _run_indices(indices: list[int]) -> tuple[np.ndarray, float, float, float, float, int]:
        tensor = np.empty((len(indices), window_size, n_modes), dtype=np.float32)
        sq_err_sum = 0.0
        abs_err_sum = 0.0
        max_abs_err = 0.0
        trend_ratio_sum = 0.0
        trend_count = 0
        total_elems = 0

        for pos, anchor in enumerate(indices):
            win = arr[anchor - window_size + 1 : anchor + 1]
            modes = _decompose_single_window(win, method=kind, method_params=method_params)
            tensor[pos] = modes.astype(np.float32)

            recon = modes.sum(axis=1)
            diff = win - recon
            sq_err_sum += float(np.sum(diff * diff))
            abs_err_sum += float(np.sum(np.abs(diff)))
            max_abs_err = max(max_abs_err, float(np.max(np.abs(diff))))
            total_elems += window_size

            win_var = float(np.var(win))
            if win_var > 1e-12:
                trend_ratio_sum += float(np.var(modes[:, 0]) / win_var)
                trend_count += 1

            if kind == "vmd" and (pos + 1) % 250 == 0:
                gc.collect()

        return tensor, sq_err_sum, abs_err_sum, max_abs_err, trend_ratio_sum, trend_count

    t0 = time.perf_counter()
    X_train, sq_tr, abs_tr, max_tr, tr_sum, tr_cnt = _run_indices(train_indices)
    X_val, sq_va, abs_va, max_va, va_sum, va_cnt = _run_indices(val_indices)
    X_test, sq_te, abs_te, max_te, te_sum, te_cnt = _run_indices(test_indices)
    elapsed_sec = time.perf_counter() - t0

    for name, tensor in (("X_train", X_train), ("X_val", X_val), ("X_test", X_test)):
        if not np.isfinite(tensor).all():
            raise ValueError(f"Non-finite values found in decomposed tensor {name}.")

    n_windows = len(train_indices) + len(val_indices) + len(test_indices)
    total_pts = n_windows * window_size
    recon_rmse = float(np.sqrt((sq_tr + sq_va + sq_te) / total_pts))
    recon_mae = float((abs_tr + abs_va + abs_te) / total_pts)
    recon_max_abs = float(max(max_tr, max_va, max_te))
    trend_denom = tr_cnt + va_cnt + te_cnt
    trend_energy_ratio = float((tr_sum + va_sum + te_sum) / trend_denom) if trend_denom > 0 else 1.0
    ms_per_window = float((elapsed_sec * 1000.0) / n_windows)

    hash_val = config_hash or compute_decomposition_hash(
        {
            "method": kind,
            "window_size": int(window_size),
            "method_params": method_params,
            "train_end": int(train_end),
            "val_end": int(val_end),
            "total_rows": int(n_total),
        }
    )

    quality_metrics: dict[str, float] = {
        "elapsed_sec": float(elapsed_sec),
        "ms_per_window": ms_per_window,
        "reconstruction_rmse": recon_rmse,
        "reconstruction_mae": recon_mae,
        "reconstruction_max_abs_err": recon_max_abs,
        "trend_energy_ratio": trend_energy_ratio,
    }

    metadata: dict[str, Any] = {
        "method": kind,
        "window_size": int(window_size),
        "n_modes": n_modes,
        "config_hash": hash_val,
        "method_params": method_params,
        "train_windows": len(train_indices),
        "val_windows": len(val_indices),
        "test_windows": len(test_indices),
        "total_windows": n_windows,
        "train_shape": list(X_train.shape),
        "val_shape": list(X_val.shape),
        "test_shape": list(X_test.shape),
        **quality_metrics,
    }

    dataset = DecomposedSplitDataset(
        method=kind,
        window_size=int(window_size),
        n_modes=n_modes,
        config_hash=hash_val,
        X_train=X_train,
        X_val=X_val,
        X_test=X_test,
        train_dates=dates_arr[train_indices],
        val_dates=dates_arr[val_indices],
        test_dates=dates_arr[test_indices],
        y_train_scaled=y_s[train_indices],
        y_val_scaled=y_s[val_indices],
        y_test_scaled=y_s[test_indices],
        y_train_raw=y_r[train_indices],
        y_val_raw=y_r[val_indices],
        y_test_raw=y_r[test_indices],
        metadata=metadata,
    )
    return dataset, quality_metrics


def save_decomposed_cache(
    dataset: DecomposedSplitDataset,
    cache_dir: str | Path = "data/decomposed",
) -> Path:
    """Persist a ``DecomposedSplitDataset`` as compressed ``.npz`` plus metadata ``.json``."""
    out_dir = resolve_project_path(cache_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    stem = f"{dataset.method}_L{dataset.window_size}_{dataset.config_hash}"
    npz_path = out_dir / f"{stem}.npz"
    json_path = out_dir / f"{stem}.json"

    np.savez_compressed(
        npz_path,
        X_train=dataset.X_train,
        X_val=dataset.X_val,
        X_test=dataset.X_test,
        train_dates=dataset.train_dates,
        val_dates=dataset.val_dates,
        test_dates=dataset.test_dates,
        y_train_scaled=dataset.y_train_scaled,
        y_val_scaled=dataset.y_val_scaled,
        y_test_scaled=dataset.y_test_scaled,
        y_train_raw=dataset.y_train_raw,
        y_val_raw=dataset.y_val_raw,
        y_test_raw=dataset.y_test_raw,
    )

    payload = {
        **dataset.metadata,
        "cache_npz": str(npz_path),
    }
    json_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    logger.info("Cached %s (L=%d, K=%d) -> %s", dataset.method.upper(), dataset.window_size, dataset.n_modes, npz_path)
    return npz_path


def load_decomposed_cache(cache_path: str | Path) -> DecomposedSplitDataset:
    """Load a cached ``.npz`` decomposition bundle and its companion ``.json`` metadata."""
    npz_path = resolve_project_path(cache_path)
    if not npz_path.exists():
        raise FileNotFoundError(f"Decomposition cache file not found: {npz_path}")

    json_path = npz_path.with_suffix(".json")
    if not json_path.exists():
        raise FileNotFoundError(f"Decomposition metadata file not found: {json_path}")

    metadata = json.loads(json_path.read_text(encoding="utf-8"))
    with np.load(npz_path, allow_pickle=False) as data:
        return DecomposedSplitDataset(
            method=str(metadata["method"]),
            window_size=int(metadata["window_size"]),
            n_modes=int(metadata["n_modes"]),
            config_hash=str(metadata["config_hash"]),
            X_train=data["X_train"],
            X_val=data["X_val"],
            X_test=data["X_test"],
            train_dates=data["train_dates"],
            val_dates=data["val_dates"],
            test_dates=data["test_dates"],
            y_train_scaled=data["y_train_scaled"],
            y_val_scaled=data["y_val_scaled"],
            y_test_scaled=data["y_test_scaled"],
            y_train_raw=data["y_train_raw"],
            y_val_raw=data["y_val_raw"],
            y_test_raw=data["y_test_raw"],
            metadata=metadata,
        )


def _load_scaled_series_for_decomposition(
    features_config_path: str | Path = "features_config.yaml",
) -> tuple[np.ndarray, int, int, np.ndarray, np.ndarray, np.ndarray]:
    """Load Train-scaled price series and aligned dates/targets from split Parquet files."""
    feat_cfg = load_yaml_config(features_config_path)
    split_cfg = feat_cfg["split"]
    splits_dir = resolve_project_path(split_cfg.get("output_dir", "data/processed/splits"))
    price_col = str(split_cfg.get("target_price_column", "hpg_close"))

    train_df = pd.read_parquet(
        splits_dir / "train_scaled.parquet", engine="pyarrow", use_threads=False
    )
    val_df = pd.read_parquet(
        splits_dir / "val_scaled.parquet", engine="pyarrow", use_threads=False
    )
    test_df = pd.read_parquet(
        splits_dir / "test_scaled.parquet", engine="pyarrow", use_threads=False
    )

    combined = pd.concat([train_df, val_df, test_df], axis=0, ignore_index=True)
    dates = pd.to_datetime(combined["trade_date"])
    if not dates.is_monotonic_increasing or not dates.is_unique:
        raise ValueError("Combined split dates are not strictly increasing.")

    series = combined[price_col].to_numpy(dtype=np.float64)
    date_strs = dates.dt.strftime("%Y-%m-%d").to_numpy(dtype=str)
    y_scaled = combined["target_next_close_scaled"].to_numpy(dtype=np.float64)
    y_raw = combined["target_next_close"].to_numpy(dtype=np.float64)

    train_end = len(train_df)
    val_end = len(train_df) + len(val_df)
    return series, train_end, val_end, date_strs, y_scaled, y_raw


def get_or_create_decomposed_dataset(
    method: str,
    window_size: int,
    models_config_path: str | Path = "models_config.yaml",
    features_config_path: str | Path = "features_config.yaml",
    force_recompute: bool = False,
) -> DecomposedSplitDataset:
    """Load cached sliding-window decomposition or compute and cache it on demand."""
    models_cfg = load_yaml_config(models_config_path)
    decomp_cfg = models_cfg["decomposition"]
    kind = method.strip().lower()
    if kind not in ("wt", "vmd"):
        raise ValueError(f"Unsupported method '{method}'. Expected 'wt' or 'vmd'.")

    method_params = dict(decomp_cfg[kind])
    cache_dir = resolve_project_path(decomp_cfg.get("cache_dir", "data/decomposed"))
    series, train_end, val_end, date_strs, y_scaled, y_raw = (
        _load_scaled_series_for_decomposition(features_config_path)
    )

    hash_payload = {
        "method": kind,
        "window_size": int(window_size),
        "method_params": method_params,
        "first_date": str(date_strs[0]),
        "last_date": str(date_strs[-1]),
        "train_rows": train_end,
        "val_rows": val_end - train_end,
        "test_rows": len(series) - val_end,
    }
    config_hash = compute_decomposition_hash(hash_payload)
    npz_path = cache_dir / f"{kind}_L{int(window_size)}_{config_hash}.npz"

    if npz_path.exists() and not force_recompute:
        logger.info("Loaded cached %s (L=%d) <- %s", kind.upper(), window_size, npz_path)
        return load_decomposed_cache(npz_path)

    dataset, _ = build_sliding_window_decomposition(
        series=series,
        train_end=train_end,
        val_end=val_end,
        window_size=int(window_size),
        method=kind,
        method_params=method_params,
        dates=date_strs,
        y_scaled=y_scaled,
        y_raw=y_raw,
        config_hash=config_hash,
    )
    save_decomposed_cache(dataset, cache_dir=cache_dir)
    return dataset


def plot_wt_vs_vmd_sample(
    window_raw: np.ndarray,
    wt_modes: np.ndarray,
    vmd_modes: np.ndarray,
    window_dates: pd.DatetimeIndex | np.ndarray,
    save_path: str | Path = "experiments/decomposition/wt_vs_vmd_sample_window.png",
    dpi: int = 300,
) -> Path:
    """Plot side-by-side WT sub-bands vs. VMD IMFs on a single historical HPG window."""
    sns.set_theme(style="whitegrid", context="paper")
    dates = pd.to_datetime(window_dates)
    wt_cols = wt_modes.shape[1]
    vmd_cols = vmd_modes.shape[1]
    n_rows = max(wt_cols, vmd_cols) + 1

    fig, axes = plt.subplots(n_rows, 2, figsize=(14, 2.2 * n_rows), sharex=True)

    axes[0, 0].plot(dates, window_raw, color="#1f77b4", linewidth=1.4)
    axes[0, 0].set_title(f"Original Scaled Window (L={len(window_raw)}) - WT View")
    axes[0, 0].set_ylabel("Scaled Price")

    axes[0, 1].plot(dates, window_raw, color="#1f77b4", linewidth=1.4)
    axes[0, 1].set_title(f"Original Scaled Window (L={len(window_raw)}) - VMD View")
    axes[0, 1].set_ylabel("Scaled Price")

    wt_labels = ["WT Trend (CA2)"] + [f"WT Detail (CD{wt_cols - i})" for i in range(1, wt_cols)]
    for row_idx in range(1, n_rows):
        ax_wt = axes[row_idx, 0]
        if row_idx - 1 < wt_cols:
            ax_wt.plot(dates, wt_modes[:, row_idx - 1], color="#2ca02c", linewidth=1.2)
            ax_wt.set_title(wt_labels[row_idx - 1])
            ax_wt.set_ylabel("Amplitude")
        else:
            ax_wt.axis("off")

        ax_vmd = axes[row_idx, 1]
        if row_idx - 1 < vmd_cols:
            ax_vmd.plot(dates, vmd_modes[:, row_idx - 1], color="#d62728", linewidth=1.2)
            ax_vmd.set_title(f"VMD IMF {row_idx} (Sorted Low -> High Freq)")
            ax_vmd.set_ylabel("Amplitude")
        else:
            ax_vmd.axis("off")

    axes[-1, 0].set_xlabel("Historical Window Date")
    axes[-1, 1].set_xlabel("Historical Window Date")
    fig.autofmt_xdate(rotation=25)
    fig.suptitle(
        "Causal Sliding-Window Signal Decomposition: Wavelet (db4, level=2) vs. VMD (K=4)",
        fontsize=13,
        fontweight="bold",
    )
    fig.tight_layout(rect=[0, 0, 1, 0.96])

    out_path = resolve_project_path(save_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    logger.info("Saved WT vs VMD comparison plot -> %s", out_path)
    return out_path


def run_decomposition_benchmark(
    models_config_path: str | Path = "models_config.yaml",
    features_config_path: str | Path = "features_config.yaml",
    force_recompute: bool = False,
) -> pd.DataFrame:
    """Compute/cache WT & VMD for all configured lookback windows and export benchmark artifacts."""
    models_cfg = load_yaml_config(models_config_path)
    decomp_cfg = models_cfg["decomposition"]
    methods = [str(m).lower() for m in decomp_cfg.get("methods", ["wt", "vmd"])]
    lookback_windows = [int(w) for w in models_cfg["sequence"]["lookback_windows"]]
    out_dir = resolve_project_path(
        decomp_cfg.get("benchmark_output_dir", "experiments/decomposition")
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    dpi = int(decomp_cfg.get("figure_dpi", 300))

    series, train_end, val_end, date_strs, _, _ = _load_scaled_series_for_decomposition(
        features_config_path
    )

    records: list[dict[str, Any]] = []
    for window_size in lookback_windows:
        for method in methods:
            ds = get_or_create_decomposed_dataset(
                method=method,
                window_size=window_size,
                models_config_path=models_config_path,
                features_config_path=features_config_path,
                force_recompute=force_recompute,
            )
            meta = ds.metadata
            records.append(
                {
                    "method": method.upper(),
                    "window_size": window_size,
                    "n_modes": ds.n_modes,
                    "config_hash": ds.config_hash,
                    "train_windows": meta["train_windows"],
                    "val_windows": meta["val_windows"],
                    "test_windows": meta["test_windows"],
                    "elapsed_sec": meta["elapsed_sec"],
                    "ms_per_window": meta["ms_per_window"],
                    "reconstruction_rmse": meta["reconstruction_rmse"],
                    "reconstruction_mae": meta["reconstruction_mae"],
                    "reconstruction_max_abs_err": meta["reconstruction_max_abs_err"],
                    "trend_energy_ratio": meta["trend_energy_ratio"],
                }
            )

    benchmark_df = pd.DataFrame(records)
    csv_path = out_dir / "decomposition_benchmark.csv"
    json_path = out_dir / "decomposition_benchmark.json"
    benchmark_df.to_csv(csv_path, index=False)
    json_path.write_text(
        json.dumps(
            {
                "lookback_windows": lookback_windows,
                "methods": methods,
                "train_end": train_end,
                "val_end": val_end,
                "results": records,
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    # Generate diagnostic comparison plot on the last L=max(lookback_windows) window of Train.
    sample_len = max(lookback_windows)
    sample_win = series[train_end - sample_len : train_end]
    sample_dates = date_strs[train_end - sample_len : train_end]
    wt_sample = _decompose_single_window(sample_win, "wt", dict(decomp_cfg["wt"]))
    vmd_sample = _decompose_single_window(sample_win, "vmd", dict(decomp_cfg["vmd"]))
    plot_wt_vs_vmd_sample(
        window_raw=sample_win,
        wt_modes=wt_sample,
        vmd_modes=vmd_sample,
        window_dates=sample_dates,
        save_path=out_dir / "wt_vs_vmd_sample_window.png",
        dpi=dpi,
    )

    logger.info("Decomposition benchmark complete -> %s", csv_path)
    return benchmark_df


def build_arg_parser() -> argparse.ArgumentParser:
    """Build CLI argument parser for Phase 2 Task T2.4 WT/VMD decomposition."""
    parser = argparse.ArgumentParser(
        description="Run Phase 2 Task T2.4: causal sliding-window WT/VMD decomposition."
    )
    parser.add_argument(
        "--models-config",
        type=str,
        default="models_config.yaml",
        help="Model YAML config filename under configs/ or path (default: models_config.yaml).",
    )
    parser.add_argument(
        "--features-config",
        type=str,
        default="features_config.yaml",
        help="Feature YAML config filename under configs/ or path (default: features_config.yaml).",
    )
    parser.add_argument(
        "--force-recompute",
        action="store_true",
        help="Ignore existing decomposition caches and recompute all WT/VMD windows.",
    )
    return parser


def main(argv: list[str] | None = None) -> None:
    """CLI entrypoint for Task T2.4 causal sliding-window WT/VMD decomposition."""
    args = build_arg_parser().parse_args(argv)
    set_global_seed(GLOBAL_SEED)
    run_decomposition_benchmark(
        models_config_path=args.models_config,
        features_config_path=args.features_config,
        force_recompute=args.force_recompute,
    )


if __name__ == "__main__":
    main()
