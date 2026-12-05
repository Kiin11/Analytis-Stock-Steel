"""ETL fetcher for global steel value-chain commodities and macroeconomic indicators.

Factors collected (matching ``global_macro_daily.factor_code``):
- ``IRON_ORE``: SGX/CME TSI Iron Ore 62% Fe CFR China Futures (``TIO=F``, fallback Sina ``I0``)
- ``COKING_COAL``: DCE Metallurgical Coking Coal Continuous Futures (Sina ``JM0``, fallback FRED)
- ``HRC_STEEL``: CME US Midwest Hot-Rolled Coil Steel Futures (``HRC=F``, fallback Sina ``HC0``)
- ``USDVND``: USD/VND Spot Exchange Rate (``VND=X`` with outlier filtering)
- ``DXY``: US Dollar Index (``DX-Y.NYB``, fallback FRED ``DTWEXBGS``)
"""

from __future__ import annotations

import argparse
import json
import re
from io import StringIO
from pathlib import Path
from typing import Any

import pandas as pd
import requests
import yfinance as yf

from src.etl.fetch_vn_equities import DEFAULT_HEADERS, retry_with_backoff
from src.utils.config import load_yaml_config, resolve_project_path
from src.utils.logger import get_logger
from src.utils.seed import GLOBAL_SEED, set_global_seed

logger = get_logger(__name__)

MACRO_COLUMNS = [
    "factor_code",
    "trade_date",
    "price_value",
    "currency_unit",
    "data_source",
]


def _finalize_macro_df(
    df: pd.DataFrame,
    factor_code: str,
    start_date: str,
    end_date: str,
    min_price: float,
    max_price: float,
) -> pd.DataFrame:
    """Validate bounds, filter date range, deduplicate, and sort macro series."""
    out = df[MACRO_COLUMNS].copy()
    out["factor_code"] = factor_code.strip().upper()
    out["trade_date"] = pd.to_datetime(out["trade_date"], errors="coerce").dt.date
    out["price_value"] = pd.to_numeric(out["price_value"], errors="coerce")

    start_dt = pd.to_datetime(start_date).date()
    end_dt = pd.to_datetime(end_date).date()

    out = out.dropna(subset=["trade_date", "price_value"]).copy()
    invalid_mask = (out["price_value"] < min_price) | (out["price_value"] > max_price)
    if invalid_mask.any():
        logger.warning(
            "Filtered %d out-of-range ticks for %s (valid range [%.2f, %.2f]).",
            int(invalid_mask.sum()),
            factor_code,
            min_price,
            max_price,
        )
        out = out.loc[~invalid_mask].copy()

    out = out[(out["trade_date"] >= start_dt) & (out["trade_date"] <= end_dt)].copy()
    out["price_value"] = out["price_value"].round(4)
    out = (
        out.sort_values("trade_date")
        .drop_duplicates(subset=["factor_code", "trade_date"], keep="last")
        .reset_index(drop=True)
    )
    if out.empty:
        raise ValueError(f"No valid observations left for {factor_code}.")
    return out


def _fetch_yfinance_macro(
    factor_code: str,
    symbol: str,
    currency_unit: str,
    start_date: str,
    end_date: str,
    min_price: float,
    max_price: float,
) -> pd.DataFrame:
    """Download daily close series from Yahoo Finance."""
    end_dt = (pd.to_datetime(end_date) + pd.Timedelta(days=1)).strftime("%Y-%m-%d")

    def _download() -> pd.DataFrame:
        df = yf.download(
            symbol,
            start=start_date,
            end=end_dt,
            auto_adjust=False,
            progress=False,
        )
        if df is None or df.empty:
            raise ValueError(f"yfinance returned empty DataFrame for {symbol}")
        return df

    raw = retry_with_backoff(_download, operation_name=f"yfinance {symbol}")
    if isinstance(raw.columns, pd.MultiIndex):
        raw.columns = [col[0] for col in raw.columns]
    raw = raw.reset_index()
    date_col = "Date" if "Date" in raw.columns else raw.columns[0]
    price_col = "Close" if "Close" in raw.columns else "Adj Close"

    frame = pd.DataFrame(
        {
            "factor_code": factor_code,
            "trade_date": raw[date_col],
            "price_value": raw[price_col],
            "currency_unit": currency_unit,
            "data_source": f"yfinance:{symbol}",
        }
    )
    return _finalize_macro_df(frame, factor_code, start_date, end_date, min_price, max_price)


def _fetch_sina_futures(
    factor_code: str,
    symbol: str,
    currency_unit: str,
    start_date: str,
    end_date: str,
    min_price: float,
    max_price: float,
) -> pd.DataFrame:
    """Download daily continuous Chinese commodity futures K-line from Sina Finance."""
    url = (
        "https://stock2.finance.sina.com.cn/futures/api/jsonp.php/"
        f"var%20_data=/InnerFuturesNewService.getDailyKLine?symbol={symbol}"
    )
    headers = {**DEFAULT_HEADERS, "Referer": "https://finance.sina.com.cn"}

    def _download() -> list[dict[str, Any]]:
        resp = requests.get(url, headers=headers, timeout=25)
        resp.raise_for_status()
        match = re.search(r"(\[\{.*\}\])", resp.text, re.DOTALL)
        if not match:
            raise ValueError(f"Unexpected Sina JSONP payload for {symbol}")
        return json.loads(match.group(1))

    records = retry_with_backoff(_download, operation_name=f"Sina futures {symbol}")
    raw = pd.DataFrame(records)
    frame = pd.DataFrame(
        {
            "factor_code": factor_code,
            "trade_date": raw["d"],
            "price_value": raw["c"],
            "currency_unit": currency_unit,
            "data_source": f"sina_futures:{symbol}",
        }
    )
    return _finalize_macro_df(frame, factor_code, start_date, end_date, min_price, max_price)


def _fetch_fred_csv(
    factor_code: str,
    series_id: str,
    currency_unit: str,
    start_date: str,
    end_date: str,
    min_price: float,
    max_price: float,
) -> pd.DataFrame:
    """Fallback downloader from FRED public CSV endpoint."""
    url = f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={series_id}"

    def _download() -> pd.DataFrame:
        resp = requests.get(url, headers=DEFAULT_HEADERS, timeout=25)
        resp.raise_for_status()
        return pd.read_csv(StringIO(resp.text))

    raw = retry_with_backoff(_download, operation_name=f"FRED {series_id}")
    date_col = raw.columns[0]
    val_col = raw.columns[1]
    frame = pd.DataFrame(
        {
            "factor_code": factor_code,
            "trade_date": raw[date_col],
            "price_value": raw[val_col],
            "currency_unit": currency_unit,
            "data_source": f"fred:{series_id}",
        }
    )
    return _finalize_macro_df(frame, factor_code, start_date, end_date, min_price, max_price)


def fetch_macro_factor(
    factor_code: str,
    start_date: str,
    end_date: str,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Fetch a single macro/commodity series with ordered provider fallbacks."""
    code = factor_code.strip().upper()

    specs: dict[str, list[tuple[str, dict[str, Any]]]] = {
        "DXY": [
            (
                "yfinance",
                {
                    "symbol": "DX-Y.NYB",
                    "currency_unit": "Index",
                    "min_price": 70.0,
                    "max_price": 140.0,
                    "description": "ICE US Dollar Index (DXY)",
                },
            ),
            (
                "fred",
                {
                    "series_id": "DTWEXBGS",
                    "currency_unit": "Index",
                    "min_price": 70.0,
                    "max_price": 160.0,
                    "description": "Nominal Broad U.S. Dollar Index (FRED)",
                },
            ),
        ],
        "USDVND": [
            (
                "yfinance",
                {
                    "symbol": "VND=X",
                    "currency_unit": "VND/USD",
                    "min_price": 15000.0,
                    "max_price": 35000.0,
                    "description": "USD/VND Exchange Rate Spot",
                },
            ),
        ],
        "HRC_STEEL": [
            (
                "yfinance",
                {
                    "symbol": "HRC=F",
                    "currency_unit": "USD/short ton",
                    "min_price": 300.0,
                    "max_price": 3000.0,
                    "description": "CME US Midwest Hot-Rolled Coil Steel Futures",
                },
            ),
            (
                "sina",
                {
                    "symbol": "HC0",
                    "currency_unit": "CNY/ton",
                    "min_price": 1500.0,
                    "max_price": 10000.0,
                    "description": "SHFE Hot-Rolled Coil Steel Continuous Futures",
                },
            ),
            (
                "fred",
                {
                    "series_id": "WPU101707",
                    "currency_unit": "Index",
                    "min_price": 50.0,
                    "max_price": 1000.0,
                    "description": "FRED PPI Hot Rolled Steel Sheet & Strip",
                },
            ),
        ],
        "IRON_ORE": [
            (
                "yfinance",
                {
                    "symbol": "TIO=F",
                    "currency_unit": "USD/ton",
                    "min_price": 40.0,
                    "max_price": 400.0,
                    "description": "SGX/CME TSI Iron Ore 62% Fe CFR China Futures",
                },
            ),
            (
                "sina",
                {
                    "symbol": "I0",
                    "currency_unit": "CNY/ton",
                    "min_price": 200.0,
                    "max_price": 2000.0,
                    "description": "DCE Iron Ore Continuous Futures",
                },
            ),
            (
                "fred",
                {
                    "series_id": "PIORECRUSDM",
                    "currency_unit": "USD/ton",
                    "min_price": 30.0,
                    "max_price": 400.0,
                    "description": "IMF Global Iron Ore 62% Fe CFR China",
                },
            ),
        ],
        "COKING_COAL": [
            (
                "sina",
                {
                    "symbol": "JM0",
                    "currency_unit": "CNY/ton",
                    "min_price": 400.0,
                    "max_price": 6000.0,
                    "description": "DCE Metallurgical Coking Coal Continuous Futures",
                },
            ),
            (
                "fred",
                {
                    "series_id": "PCOALAUUSDM",
                    "currency_unit": "USD/ton",
                    "min_price": 30.0,
                    "max_price": 800.0,
                    "description": "IMF Global Coal Benchmark (Australia)",
                },
            ),
            (
                "yfinance",
                {
                    "symbol": "MTF=F",
                    "currency_unit": "USD/ton",
                    "min_price": 30.0,
                    "max_price": 800.0,
                    "description": "Rotterdam Coal Futures",
                },
            ),
        ],
    }

    if code not in specs:
        raise ValueError(f"Unsupported macro factor code: {code}")

    last_exc: Exception | None = None
    for provider, params in specs[code]:
        try:
            if provider == "yfinance":
                df = _fetch_yfinance_macro(
                    factor_code=code,
                    symbol=params["symbol"],
                    currency_unit=params["currency_unit"],
                    start_date=start_date,
                    end_date=end_date,
                    min_price=params["min_price"],
                    max_price=params["max_price"],
                )
            elif provider == "sina":
                df = _fetch_sina_futures(
                    factor_code=code,
                    symbol=params["symbol"],
                    currency_unit=params["currency_unit"],
                    start_date=start_date,
                    end_date=end_date,
                    min_price=params["min_price"],
                    max_price=params["max_price"],
                )
            else:
                df = _fetch_fred_csv(
                    factor_code=code,
                    series_id=params["series_id"],
                    currency_unit=params["currency_unit"],
                    start_date=start_date,
                    end_date=end_date,
                    min_price=params["min_price"],
                    max_price=params["max_price"],
                )

            # Ensure pre-2018-01-02 coverage exists for zero-NULL LOCF on HPG start date
            if df["trade_date"].min() > pd.to_datetime("2018-01-01").date():
                raise ValueError(
                    f"{code} via {provider} starts too late ({df['trade_date'].min()})"
                )

            meta = {
                "factor_code": code,
                "provider": provider,
                "source_tag": str(df["data_source"].iloc[0]),
                "description": params["description"],
                "currency_unit": params["currency_unit"],
                "rows": len(df),
                "first_date": str(df["trade_date"].min()),
                "last_date": str(df["trade_date"].max()),
                "min_price": float(df["price_value"].min()),
                "max_price": float(df["price_value"].max()),
            }
            logger.info(
                "Fetched %s via %s (%d rows, %s -> %s).",
                code,
                meta["source_tag"],
                meta["rows"],
                meta["first_date"],
                meta["last_date"],
            )
            return df, meta
        except Exception as exc:  # noqa: BLE001
            last_exc = exc
            logger.warning("Provider %s failed for %s: %s", provider, code, exc)

    raise RuntimeError(f"All providers failed for macro factor {code}") from last_exc


def fetch_all_global_macro(
    features_config_path: str = "features_config.yaml",
    factors: list[str] | None = None,
) -> dict[str, Path]:
    """Fetch configured macro/commodity factors and save CSVs under ``data/raw/``.

    Args:
        features_config_path: Path or filename of features YAML config.
        factors: Optional subset of macro factor codes (e.g. ``["IRON_ORE", "DXY"]``).
            Defaults to all factors configured in ``features_config.yaml``.

    Returns:
        Mapping from factor code to output CSV path.
    """
    cfg = load_yaml_config(features_config_path)
    uni = cfg["data_universe"]
    raw_dir = resolve_project_path(uni.get("raw_dir", "data/raw"))
    raw_dir.mkdir(parents=True, exist_ok=True)

    start_date = str(uni.get("macro_pre_buffer_start", "2017-12-15"))
    end_date = str(uni.get("end_date", "2026-06-30"))
    configured_factors = [str(f).strip().upper() for f in uni["macro_factors"]]
    target_factors = (
        [str(f).strip().upper() for f in factors] if factors is not None else configured_factors
    )

    meta_path = raw_dir / "macro_sources_metadata.json"
    metadata: dict[str, dict[str, Any]] = {}
    if factors is not None and meta_path.exists():
        metadata = json.loads(meta_path.read_text(encoding="utf-8"))

    output_paths: dict[str, Path] = {}

    for factor_code in target_factors:
        df, meta = fetch_macro_factor(factor_code, start_date=start_date, end_date=end_date)
        out_csv = raw_dir / f"macro_{factor_code}.csv"
        df.to_csv(out_csv, index=False)
        output_paths[factor_code] = out_csv
        metadata[factor_code] = meta

    meta_path.write_text(json.dumps(metadata, indent=2, ensure_ascii=False), encoding="utf-8")
    logger.info("Saved macro metadata -> %s", meta_path)
    return output_paths


def build_arg_parser() -> argparse.ArgumentParser:
    """Build CLI argument parser for Phase 1 Task T1.3 global macro & commodities fetcher."""
    parser = argparse.ArgumentParser(
        description=(
            "Run Phase 1 Task T1.3: fetch global macro & steel commodities "
            "(IRON_ORE, COKING_COAL, HRC_STEEL, USDVND, DXY)."
        )
    )
    parser.add_argument(
        "--config",
        type=str,
        default="features_config.yaml",
        help="YAML config filename under configs/ or path (default: features_config.yaml).",
    )
    parser.add_argument(
        "--factor",
        type=str,
        nargs="+",
        default=None,
        help="Optional factor code(s) to fetch (e.g. --factor IRON_ORE or --factor USDVND DXY).",
    )
    return parser


def main(argv: list[str] | None = None) -> None:
    """CLI entrypoint for Task T1.3 global macro & commodities fetcher."""
    args = build_arg_parser().parse_args(argv)
    set_global_seed(GLOBAL_SEED)
    fetch_all_global_macro(features_config_path=args.config, factors=args.factor)


if __name__ == "__main__":
    main()
