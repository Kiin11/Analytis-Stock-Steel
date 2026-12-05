"""Descriptive statistics, ADF stationarity tests, and ACF/PACF diagnostics (Task T2.2)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy import stats
from statsmodels.graphics.tsaplots import plot_acf, plot_pacf
from statsmodels.tsa.stattools import acf, adfuller, pacf

from src.utils.config import load_yaml_config, resolve_project_path
from src.utils.logger import get_logger
from src.utils.seed import GLOBAL_SEED, set_global_seed

logger = get_logger(__name__)

DEFAULT_DESCRIPTIVE_COLUMNS: list[str] = [
    "hpg_close",
    "hpg_volume",
    "hpg_log_return",
    "hsg_close",
    "nkg_close",
    "vnindex_close",
    "iron_ore_price",
    "coking_coal_price",
    "hrc_steel_price",
    "usdvnd_rate",
    "dxy_index_lag1",
    "rsi_14",
    "macd_line",
    "atr_14",
]

DEFAULT_ADF_COLUMNS: list[str] = [
    "hpg_close",
    "hpg_close_diff1",
    "hpg_log_return",
    "hsg_close",
    "hsg_log_return",
    "nkg_close",
    "nkg_log_return",
    "vnindex_close",
    "vnindex_log_return",
    "iron_ore_price",
    "iron_ore_log_return",
    "coking_coal_price",
    "coking_coal_log_return",
    "hrc_steel_price",
    "hrc_steel_log_return",
    "usdvnd_rate",
    "usdvnd_log_return",
    "dxy_index_lag1",
    "dxy_log_return",
]


def compute_descriptive_stats(
    df: pd.DataFrame,
    columns: list[str] | None = None,
) -> pd.DataFrame:
    """Compute descriptive summary statistics and Jarque-Bera normality tests.

    Args:
        df: Feature DataFrame.
        columns: Optional list of numeric columns to summarize. If None, uses
            all numeric columns in ``df`` excluding lag-day audit flags.

    Returns:
        DataFrame with one row per variable and summary/normality statistics.
    """
    if columns is None:
        excluded = {"iron_ore_lag_days", "hrc_steel_lag_days", "dxy_lag_days"}
        target_cols = [
            col
            for col in df.select_dtypes(include=[np.number]).columns
            if col not in excluded
        ]
    else:
        target_cols = [col for col in columns if col in df.columns]

    records: list[dict[str, Any]] = []
    for col in target_cols:
        series = df[col].dropna().astype(float)
        if series.empty:
            continue
        vals = series.to_numpy()
        jb_stat, jb_pval = stats.jarque_bera(vals)
        std_val = float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0
        skew_val = float(stats.skew(vals, bias=False)) if std_val > 0 else 0.0
        kurt_val = float(stats.kurtosis(vals, fisher=True, bias=False)) if std_val > 0 else 0.0

        records.append(
            {
                "variable": col,
                "count": len(vals),
                "mean": float(np.mean(vals)),
                "std": std_val,
                "min": float(np.min(vals)),
                "q25": float(np.percentile(vals, 25)),
                "median": float(np.median(vals)),
                "q75": float(np.percentile(vals, 75)),
                "max": float(np.max(vals)),
                "skewness": skew_val,
                "kurtosis": kurt_val,
                "jarque_bera_stat": float(jb_stat),
                "jarque_bera_pvalue": float(jb_pval),
            }
        )

    return pd.DataFrame(records)


def run_adf_test(
    series: pd.Series,
    name: str,
    regression: str = "c",
    autolag: str = "AIC",
    significance_level: float = 0.05,
) -> dict[str, Any]:
    """Run the Augmented Dickey-Fuller (ADF) unit-root test on a single series.

    Args:
        series: Time-ordered numeric series.
        name: Human-readable variable identifier.
        regression: Trend order in ADF test (``'c'``, ``'ct'``, ``'ctt'``, or ``'n'``).
        autolag: Lag selection criterion (default ``'AIC'``).
        significance_level: Alpha threshold to reject the unit-root null hypothesis.

    Returns:
        Dictionary containing test statistic, p-value, critical values, and stationarity verdict.
    """
    clean = series.dropna().astype(float)
    if len(clean) < 20:
        raise ValueError(f"Series '{name}' is too short for ADF test ({len(clean)} observations).")

    adf_stat, p_value, used_lag, n_obs, crit_vals, _ = adfuller(
        clean.to_numpy(),
        regression=regression,
        autolag=autolag,
        result_object=False,
    )
    is_stationary = bool(p_value < significance_level)
    conclusion = (
        f"Stationary (reject H0 at alpha={significance_level})"
        if is_stationary
        else f"Non-stationary (fail to reject H0 at alpha={significance_level})"
    )

    return {
        "variable": name,
        "adf_statistic": float(adf_stat),
        "p_value": float(p_value),
        "used_lag": int(used_lag),
        "n_obs": int(n_obs),
        "crit_1pct": float(crit_vals["1%"]),
        "crit_5pct": float(crit_vals["5%"]),
        "crit_10pct": float(crit_vals["10%"]),
        "is_stationary": is_stationary,
        "conclusion": conclusion,
    }


def run_adf_suite(
    df: pd.DataFrame,
    columns: list[str] | None = None,
    regression: str = "c",
    autolag: str = "AIC",
    significance_level: float = 0.05,
) -> pd.DataFrame:
    """Run ADF unit-root tests across price levels, first differences, and log-returns.

    Args:
        df: Chronologically ordered feature DataFrame.
        columns: Optional list of column names to test. If None, uses
            :data:`DEFAULT_ADF_COLUMNS` (auto-computing ``hpg_close_diff1`` if absent).
        regression: ADF regression type (default ``'c'``).
        autolag: ADF lag selection method (default ``'AIC'``).
        significance_level: Threshold for rejecting unit root (default ``0.05``).

    Returns:
        DataFrame of ADF results sorted in input column order.
    """
    work = df.copy()
    if "hpg_close_diff1" not in work.columns and "hpg_close" in work.columns:
        work["hpg_close_diff1"] = work["hpg_close"].astype(float).diff()

    target_cols = columns if columns is not None else DEFAULT_ADF_COLUMNS
    results: list[dict[str, Any]] = []
    for col in target_cols:
        if col not in work.columns:
            logger.warning("Skipping ADF test for missing column: %s", col)
            continue
        results.append(
            run_adf_test(
                work[col],
                name=col,
                regression=regression,
                autolag=autolag,
                significance_level=significance_level,
            )
        )

    return pd.DataFrame(results)


def compute_acf_pacf_values(series: pd.Series, nlags: int = 40) -> pd.DataFrame:
    """Compute ACF and PACF values with 95% confidence bounds up to ``nlags``.

    Args:
        series: Time-ordered stationary or non-stationary series.
        nlags: Maximum lag order to evaluate.

    Returns:
        DataFrame with columns ``lag``, ``acf``, ``acf_ci_low``, ``acf_ci_high``,
        ``pacf``, ``pacf_ci_low``, ``pacf_ci_high``.
    """
    clean = series.dropna().astype(float).to_numpy()
    effective_lags = min(int(nlags), max(1, (len(clean) // 2) - 1))

    acf_vals, acf_conf = acf(
        clean, nlags=effective_lags, alpha=0.05, fft=True, result_object=False
    )
    pacf_vals, pacf_conf = pacf(clean, nlags=effective_lags, method="ywm", alpha=0.05)

    return pd.DataFrame(
        {
            "lag": np.arange(effective_lags + 1, dtype=int),
            "acf": acf_vals,
            "acf_ci_low": acf_conf[:, 0],
            "acf_ci_high": acf_conf[:, 1],
            "pacf": pacf_vals,
            "pacf_ci_low": pacf_conf[:, 0],
            "pacf_ci_high": pacf_conf[:, 1],
        }
    )


def plot_acf_pacf_panel(
    df: pd.DataFrame,
    price_col: str = "hpg_close",
    return_col: str = "hpg_log_return",
    nlags: int = 40,
    save_path: str | Path = "experiments/stationarity/hpg_acf_pacf.png",
    dpi: int = 300,
) -> Path:
    """Plot a 2x2 ACF/PACF diagnostic panel for HPG price level vs. log-return.

    Args:
        df: Feature DataFrame containing ``price_col`` and ``return_col``.
        price_col: Price level column name.
        return_col: Log-return column name.
        nlags: Number of lags to display.
        save_path: Output PNG path.
        dpi: Figure resolution in dots per inch (default 300).

    Returns:
        Resolved output ``Path``.
    """
    sns.set_theme(style="whitegrid", context="paper")
    price_series = df[price_col].dropna().astype(float)
    return_series = df[return_col].dropna().astype(float)
    effective_lags = min(int(nlags), max(1, (min(len(price_series), len(return_series)) // 2) - 1))

    fig, axes = plt.subplots(2, 2, figsize=(13, 8))

    plot_acf(price_series, lags=effective_lags, ax=axes[0, 0], zero=False)
    axes[0, 0].set_title(f"ACF - {price_col} (Price Level)")
    axes[0, 0].set_xlabel("Lag (Sessions)")
    axes[0, 0].set_ylabel("Autocorrelation")

    plot_pacf(price_series, lags=effective_lags, method="ywm", ax=axes[0, 1], zero=False)
    axes[0, 1].set_title(f"PACF - {price_col} (Price Level)")
    axes[0, 1].set_xlabel("Lag (Sessions)")
    axes[0, 1].set_ylabel("Partial Autocorrelation")

    plot_acf(return_series, lags=effective_lags, ax=axes[1, 0], zero=False)
    axes[1, 0].set_title(f"ACF - {return_col} (Stationary Log-Return)")
    axes[1, 0].set_xlabel("Lag (Sessions)")
    axes[1, 0].set_ylabel("Autocorrelation")

    plot_pacf(return_series, lags=effective_lags, method="ywm", ax=axes[1, 1], zero=False)
    axes[1, 1].set_title(f"PACF - {return_col} (Stationary Log-Return)")
    axes[1, 1].set_xlabel("Lag (Sessions)")
    axes[1, 1].set_ylabel("Partial Autocorrelation")

    fig.suptitle(
        "HPG Adjusted Close vs. Log-Return: Autocorrelation Diagnostics",
        fontsize=13,
        fontweight="bold",
    )
    fig.tight_layout(rect=[0, 0, 1, 0.96])

    out_path = resolve_project_path(save_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    logger.info("Saved ACF/PACF panel plot -> %s", out_path)
    return out_path


def plot_price_and_return_overview(
    df: pd.DataFrame,
    date_col: str = "trade_date",
    price_col: str = "hpg_close",
    return_col: str = "hpg_log_return",
    save_path: str | Path = "experiments/stationarity/hpg_price_and_return_series.png",
    dpi: int = 300,
) -> Path:
    """Plot HPG adjusted close price and daily log-return highlighting 2021-2022 steel cycle.

    Args:
        df: Feature DataFrame sorted by date.
        date_col: Date column name.
        price_col: Adjusted close price column.
        return_col: Log-return column.
        save_path: Output PNG path.
        dpi: Resolution in DPI (default 300).

    Returns:
        Resolved output ``Path``.
    """
    sns.set_theme(style="whitegrid", context="paper")
    dates = pd.to_datetime(df[date_col])
    prices = df[price_col].astype(float)
    returns = df[return_col].astype(float)

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(13, 7.5), sharex=True)

    ax1.plot(dates, prices, color="#1f77b4", linewidth=1.4, label="HPG Adjusted Close (VND)")
    ax1.axvspan(
        pd.Timestamp("2021-09-01"),
        pd.Timestamp("2021-12-31"),
        color="#ff7f0e",
        alpha=0.16,
        label="2021 Steel Cycle Peak",
    )
    ax1.axvspan(
        pd.Timestamp("2022-01-01"),
        pd.Timestamp("2022-12-31"),
        color="#d62728",
        alpha=0.12,
        label="2022 Steel Cycle Crash",
    )
    ax1.set_title("HPG Adjusted Closing Price (2018-2026) & Steel Cycle Regimes")
    ax1.set_ylabel("Price (VND)")
    ax1.legend(loc="upper left", frameon=True)

    ax2.plot(dates, returns, color="#2ca02c", linewidth=0.9, alpha=0.85, label="Daily Log-Return")
    ax2.axhline(0.0, color="black", linewidth=0.8, linestyle="--", alpha=0.6)
    ax2.set_title("HPG Daily Log-Return Series (Volatility Clustering)")
    ax2.set_ylabel("Log-Return")
    ax2.set_xlabel("Trading Date")
    ax2.xaxis.set_major_locator(mdates.YearLocator())
    ax2.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    ax2.legend(loc="upper left", frameon=True)

    fig.tight_layout()
    out_path = resolve_project_path(save_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    logger.info("Saved HPG price & log-return overview plot -> %s", out_path)
    return out_path


def run_stationarity_analysis(
    features_df: pd.DataFrame | None = None,
    features_config_path: str | Path = "features_config.yaml",
) -> dict[str, Any]:
    """Execute Task T2.2 end-to-end: descriptive stats, ADF tests, and ACF/PACF diagnostics.

    Args:
        features_df: Optional pre-loaded feature DataFrame. If None, loads from
            ``data/processed/features.parquet``.
        features_config_path: Path or filename of ``features_config.yaml``.

    Returns:
        Summary dictionary with paths and key ADF findings.
    """
    cfg = load_yaml_config(features_config_path)
    stat_cfg = cfg.get("stationarity", {})

    if features_df is None:
        feat_path = resolve_project_path(
            cfg["data_universe"].get("features_parquet_path", "data/processed/features.parquet")
        )
        if not feat_path.exists():
            raise FileNotFoundError(f"Features Parquet not found: {feat_path}")
        df = pd.read_parquet(feat_path)
    else:
        df = features_df.copy()

    df["trade_date"] = pd.to_datetime(df["trade_date"])
    df = df.sort_values("trade_date", kind="mergesort").reset_index(drop=True)

    out_dir = resolve_project_path(stat_cfg.get("output_dir", "experiments/stationarity"))
    out_dir.mkdir(parents=True, exist_ok=True)

    regression = str(stat_cfg.get("adf_regression", "c"))
    autolag = str(stat_cfg.get("adf_autolag", "AIC"))
    sig_level = float(stat_cfg.get("significance_level", 0.05))
    nlags = int(stat_cfg.get("acf_pacf_lags", 40))
    dpi = int(stat_cfg.get("figure_dpi", 300))
    price_col = str(stat_cfg.get("price_column", "hpg_close"))
    return_col = str(stat_cfg.get("return_column", "hpg_log_return"))

    desc_df = compute_descriptive_stats(df, columns=DEFAULT_DESCRIPTIVE_COLUMNS)
    desc_path = out_dir / "descriptive_stats.csv"
    desc_df.to_csv(desc_path, index=False)

    adf_df = run_adf_suite(
        df,
        columns=DEFAULT_ADF_COLUMNS,
        regression=regression,
        autolag=autolag,
        significance_level=sig_level,
    )
    adf_path = out_dir / "adf_test_results.csv"
    adf_df.to_csv(adf_path, index=False)

    price_acf_df = compute_acf_pacf_values(df[price_col], nlags=nlags)
    price_acf_path = out_dir / "hpg_close_acf_pacf.csv"
    price_acf_df.to_csv(price_acf_path, index=False)

    ret_acf_df = compute_acf_pacf_values(df[return_col], nlags=nlags)
    ret_acf_path = out_dir / "hpg_log_return_acf_pacf.csv"
    ret_acf_df.to_csv(ret_acf_path, index=False)

    acf_plot_path = plot_acf_pacf_panel(
        df,
        price_col=price_col,
        return_col=return_col,
        nlags=nlags,
        save_path=out_dir / "hpg_acf_pacf.png",
        dpi=dpi,
    )
    series_plot_path = plot_price_and_return_overview(
        df,
        date_col="trade_date",
        price_col=price_col,
        return_col=return_col,
        save_path=out_dir / "hpg_price_and_return_series.png",
        dpi=dpi,
    )

    adf_lookup = adf_df.set_index("variable").to_dict(orient="index")
    summary: dict[str, Any] = {
        "rows_analyzed": len(df),
        "first_date": str(df["trade_date"].min().date()),
        "last_date": str(df["trade_date"].max().date()),
        "significance_level": sig_level,
        "hpg_close_adf": adf_lookup.get(price_col, {}),
        "hpg_close_diff1_adf": adf_lookup.get("hpg_close_diff1", {}),
        "hpg_log_return_adf": adf_lookup.get(return_col, {}),
        "artifacts": {
            "descriptive_stats_csv": str(desc_path),
            "adf_test_results_csv": str(adf_path),
            "hpg_close_acf_pacf_csv": str(price_acf_path),
            "hpg_log_return_acf_pacf_csv": str(ret_acf_path),
            "hpg_acf_pacf_png": str(acf_plot_path),
            "hpg_price_and_return_series_png": str(series_plot_path),
        },
    }
    summary_path = out_dir / "stationarity_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    logger.info(
        "Stationarity analysis complete -> %s (ADF p-value %s=%.4g, %s=%.4g)",
        out_dir,
        price_col,
        adf_lookup.get(price_col, {}).get("p_value", float("nan")),
        return_col,
        adf_lookup.get(return_col, {}).get("p_value", float("nan")),
    )
    return summary


def build_arg_parser() -> argparse.ArgumentParser:
    """Build CLI argument parser for Phase 2 Task T2.2 stationarity diagnostics."""
    parser = argparse.ArgumentParser(
        description="Run Phase 2 Task T2.2: descriptive stats, ADF tests, and ACF/PACF."
    )
    parser.add_argument(
        "--features-config",
        type=str,
        default="features_config.yaml",
        help="Feature YAML config filename under configs/ or path (default: features_config.yaml).",
    )
    return parser


def main(argv: list[str] | None = None) -> None:
    """CLI entrypoint for Task T2.2 descriptive statistics, ADF, and ACF/PACF."""
    args = build_arg_parser().parse_args(argv)
    set_global_seed(GLOBAL_SEED)
    run_stationarity_analysis(features_config_path=args.features_config)


if __name__ == "__main__":
    main()
