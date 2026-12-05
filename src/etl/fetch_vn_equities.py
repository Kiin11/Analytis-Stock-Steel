"""ETL fetcher for Vietnamese equities (HPG from local CafeF Excel; HSG, NKG, VNINDEX via API).

Ensures strict schema alignment with ``market_equity_daily``:
- ``HPG``, ``HSG``, ``NKG`` prices are standardized to VND (x1000 from thousand-VND feeds).
- ``VNINDEX`` is stored in index points.
- All prices satisfy ``> 0`` and ``high_price >= low_price``.
"""

from __future__ import annotations

import argparse
import json
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import requests

from src.utils.config import load_yaml_config, resolve_project_path
from src.utils.logger import get_logger
from src.utils.seed import GLOBAL_SEED, set_global_seed

logger = get_logger(__name__)

EQUITY_COLUMNS = [
    "ticker",
    "trade_date",
    "open_price",
    "high_price",
    "low_price",
    "close_price",
    "adj_close_price",
    "volume",
    "turnover",
    "data_source",
]

VNDIRECT_STOCK_URL = "https://api-finfo.vndirect.com.vn/v4/stock_prices"
VNDIRECT_INDEX_URL = "https://api-finfo.vndirect.com.vn/v4/vnmarket_prices"
CAFEF_API_URL = "https://cafef.vn/du-lieu/Ajax/PageNew/DataHistory/PriceHistory.ashx"

DEFAULT_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36"
    ),
    "Accept": "application/json, text/plain, */*",
}


def retry_with_backoff(
    func: Callable[[], Any],
    max_retries: int = 4,
    base_delay: float = 1.5,
    operation_name: str = "request",
) -> Any:
    """Execute ``func`` with exponential backoff retries on transient failures."""
    last_exc: Exception | None = None
    for attempt in range(1, max_retries + 1):
        try:
            return func()
        except Exception as exc:  # noqa: BLE001
            last_exc = exc
            if attempt == max_retries:
                break
            sleep_sec = base_delay * (2 ** (attempt - 1))
            logger.warning(
                "%s failed (attempt %d/%d): %s. Retrying in %.1fs...",
                operation_name,
                attempt,
                max_retries,
                exc,
                sleep_sec,
            )
            time.sleep(sleep_sec)
    raise RuntimeError(f"{operation_name} failed after {max_retries} attempts") from last_exc


def _validate_and_finalize_equity_df(df: pd.DataFrame, ticker: str) -> pd.DataFrame:
    """Normalize types, enforce schema constraints, sort, and deduplicate equity data."""
    if df.empty:
        raise ValueError(f"Empty DataFrame produced for ticker {ticker}.")

    out = df[EQUITY_COLUMNS].copy()
    out["ticker"] = out["ticker"].astype(str).str.strip().str.upper()
    out["trade_date"] = pd.to_datetime(out["trade_date"]).dt.date

    price_cols = ["open_price", "high_price", "low_price", "close_price", "adj_close_price"]
    for col in price_cols:
        out[col] = pd.to_numeric(out[col], errors="coerce")
        out.loc[out[col] <= 0, col] = np.nan

    out["volume"] = pd.to_numeric(out["volume"], errors="coerce").fillna(0).clip(lower=0)
    out["volume"] = out["volume"].round().astype("int64")
    out["turnover"] = (
        pd.to_numeric(out["turnover"], errors="coerce").fillna(0.0).clip(lower=0.0).round(2)
    )

    # Drop rows missing mandatory target adj_close_price
    out = out.dropna(subset=["trade_date", "adj_close_price"]).copy()

    # Repair rare corrupted high < low if O/H/L are present
    ohlc_present = out[["open_price", "high_price", "low_price", "close_price"]].notna().all(axis=1)
    bad_hl = ohlc_present & (out["high_price"] < out["low_price"])
    if bad_hl.any():
        logger.warning("Sanitizing %d rows with high < low for %s.", int(bad_hl.sum()), ticker)
        row_max = out.loc[bad_hl, ["open_price", "high_price", "low_price", "close_price"]].max(
            axis=1
        )
        row_min = out.loc[bad_hl, ["open_price", "high_price", "low_price", "close_price"]].min(
            axis=1
        )
        out.loc[bad_hl, "high_price"] = row_max
        out.loc[bad_hl, "low_price"] = row_min

    for col in price_cols:
        out[col] = out[col].round(2)

    out = out.sort_values("trade_date").drop_duplicates(subset=["ticker", "trade_date"], keep="last")
    out = out.reset_index(drop=True)
    return out


def load_cafef_excel_dir(import_dir: str | Path, ticker: str = "HPG") -> pd.DataFrame:
    """Load and standardize CafeF historical price Excel files for a ticker.

    CafeF Excel stores stock prices in thousand VND (e.g., ``30.95`` = ``30,950`` VND)
    and matched/put-through values in billion VND. This loader converts all prices
    to VND (``* 1000``) and turnover to VND (``* 1e9``).

    Args:
        import_dir: Directory containing ``CafeF_LichSuGia_*.xlsx`` files.
        ticker: Target stock ticker (default ``'HPG'``).

    Returns:
        Standardized DataFrame matching ``market_equity_daily`` columns.
    """
    folder = resolve_project_path(import_dir)
    if not folder.exists():
        raise FileNotFoundError(f"Import directory not found: {folder}")

    ticker_upper = ticker.strip().upper()
    files = sorted(folder.glob(f"*{ticker_upper}*.xlsx"))
    if not files:
        raise FileNotFoundError(f"No Excel files matching *{ticker_upper}*.xlsx in {folder}")

    frames: list[pd.DataFrame] = []
    for path in files:
        logger.info("Reading local CafeF Excel file: %s", path.name)
        raw = pd.read_excel(path, engine="openpyxl")
        raw.columns = [str(c).strip() for c in raw.columns]

        if "Mã" in raw.columns:
            mask = raw["Mã"].isna() | (raw["Mã"].astype(str).str.strip().str.upper() == ticker_upper)
            raw = raw.loc[mask].copy()

        trade_dates = pd.to_datetime(raw["Ngày"], format="%d/%m/%Y", dayfirst=True, errors="coerce")
        vol_match = pd.to_numeric(raw.get("Khối lượng khớp lệnh"), errors="coerce").fillna(0.0)
        vol_pt = pd.to_numeric(raw.get("Khối lượng thỏa thuận"), errors="coerce").fillna(0.0)
        val_match = pd.to_numeric(raw.get("Giá trị khớp lệnh"), errors="coerce").fillna(0.0)
        val_pt = pd.to_numeric(raw.get("Giá trị thỏa thuận"), errors="coerce").fillna(0.0)

        frame = pd.DataFrame(
            {
                "ticker": ticker_upper,
                "trade_date": trade_dates,
                "open_price": pd.to_numeric(raw["Giá mở cửa"], errors="coerce") * 1000.0,
                "high_price": pd.to_numeric(raw["Giá cao nhất"], errors="coerce") * 1000.0,
                "low_price": pd.to_numeric(raw["Giá thấp nhất"], errors="coerce") * 1000.0,
                "close_price": pd.to_numeric(raw["Giá đóng cửa"], errors="coerce") * 1000.0,
                "adj_close_price": pd.to_numeric(raw["Giá điều chỉnh"], errors="coerce") * 1000.0,
                "volume": vol_match + vol_pt,
                "turnover": (val_match + val_pt) * 1_000_000_000.0,
                "data_source": "cafef_excel",
            }
        )
        frames.append(frame)

    combined = pd.concat(frames, ignore_index=True)
    result = _validate_and_finalize_equity_df(combined, ticker=ticker_upper)
    logger.info(
        "Loaded %d rows for %s from %d CafeF Excel files (%s -> %s).",
        len(result),
        ticker_upper,
        len(files),
        result["trade_date"].min(),
        result["trade_date"].max(),
    )
    return result


def fetch_vndirect_equity(
    ticker: str,
    start_date: str,
    end_date: str,
    is_index: bool = False,
) -> pd.DataFrame:
    """Fetch daily equity or index history from the VNDIRECT public finfo API.

    Args:
        ticker: Stock or index code (e.g., ``'HSG'``, ``'NKG'``, ``'VNINDEX'``).
        start_date: Inclusive start date (``YYYY-MM-DD``).
        end_date: Inclusive end date (``YYYY-MM-DD``).
        is_index: True for market index (keeps index points); False for equities (*1000 VND).

    Returns:
        Standardized DataFrame matching ``market_equity_daily`` columns.
    """
    ticker_upper = ticker.strip().upper()
    url = VNDIRECT_INDEX_URL if is_index else VNDIRECT_STOCK_URL
    all_records: list[dict[str, Any]] = []
    page = 1
    page_size = 3000

    while True:
        params = {
            "sort": "date:asc",
            "q": f"code:{ticker_upper}~date:gte:{start_date}~date:lte:{end_date}",
            "size": page_size,
            "page": page,
        }

        def _do_request(req_params: dict[str, Any] = params) -> dict[str, Any]:
            resp = requests.get(url, params=req_params, headers=DEFAULT_HEADERS, timeout=25)
            resp.raise_for_status()
            return resp.json()

        payload = retry_with_backoff(
            _do_request,
            operation_name=f"VNDIRECT {ticker_upper} page {page}",
        )
        batch = payload.get("data", [])
        if not batch:
            break
        all_records.extend(batch)
        total_pages = int(payload.get("totalPages", 1))
        if page >= total_pages:
            break
        page += 1

    if not all_records:
        raise ValueError(f"VNDIRECT returned 0 rows for {ticker_upper}.")

    raw = pd.DataFrame(all_records)
    if is_index:
        frame = pd.DataFrame(
            {
                "ticker": ticker_upper,
                "trade_date": raw["date"],
                "open_price": pd.to_numeric(raw.get("open"), errors="coerce"),
                "high_price": pd.to_numeric(raw.get("high"), errors="coerce"),
                "low_price": pd.to_numeric(raw.get("low"), errors="coerce"),
                "close_price": pd.to_numeric(raw.get("close"), errors="coerce"),
                "adj_close_price": pd.to_numeric(raw.get("close"), errors="coerce"),
                "volume": pd.to_numeric(raw.get("accumulatedVol"), errors="coerce").fillna(0.0),
                "turnover": pd.to_numeric(raw.get("accumulatedVal"), errors="coerce").fillna(0.0),
                "data_source": "vndirect_api",
            }
        )
    else:
        close_num = pd.to_numeric(raw.get("close"), errors="coerce")
        scale = 1000.0 if close_num.median() < 1000.0 else 1.0
        vol_nm = pd.to_numeric(raw.get("nmVolume"), errors="coerce").fillna(0.0)
        vol_pt = pd.to_numeric(raw.get("ptVolume"), errors="coerce").fillna(0.0)
        val_nm = pd.to_numeric(raw.get("nmValue"), errors="coerce").fillna(0.0)
        val_pt = pd.to_numeric(raw.get("ptValue"), errors="coerce").fillna(0.0)
        adj_col = raw.get("adClose") if "adClose" in raw.columns else raw.get("close")

        frame = pd.DataFrame(
            {
                "ticker": ticker_upper,
                "trade_date": raw["date"],
                "open_price": pd.to_numeric(raw.get("open"), errors="coerce") * scale,
                "high_price": pd.to_numeric(raw.get("high"), errors="coerce") * scale,
                "low_price": pd.to_numeric(raw.get("low"), errors="coerce") * scale,
                "close_price": close_num * scale,
                "adj_close_price": pd.to_numeric(adj_col, errors="coerce") * scale,
                "volume": vol_nm + vol_pt,
                "turnover": val_nm + val_pt,
                "data_source": "vndirect_api",
            }
        )

    result = _validate_and_finalize_equity_df(frame, ticker=ticker_upper)
    logger.info(
        "Fetched %d rows for %s from VNDIRECT (%s -> %s).",
        len(result),
        ticker_upper,
        result["trade_date"].min(),
        result["trade_date"].max(),
    )
    return result


def fetch_yfinance_equity(
    ticker: str,
    yf_symbol: str,
    start_date: str,
    end_date: str,
) -> pd.DataFrame:
    """Fallback fetcher for Vietnamese stocks using Yahoo Finance."""
    import yfinance as yf

    ticker_upper = ticker.strip().upper()
    end_dt = (pd.to_datetime(end_date) + pd.Timedelta(days=1)).strftime("%Y-%m-%d")

    def _download() -> pd.DataFrame:
        df = yf.download(
            yf_symbol,
            start=start_date,
            end=end_dt,
            auto_adjust=False,
            progress=False,
        )
        if df is None or df.empty:
            raise ValueError(f"yfinance returned empty DataFrame for {yf_symbol}")
        return df

    raw = retry_with_backoff(_download, operation_name=f"yfinance {yf_symbol}")
    if isinstance(raw.columns, pd.MultiIndex):
        raw.columns = [col[0] for col in raw.columns]

    raw = raw.reset_index()
    date_col = "Date" if "Date" in raw.columns else raw.columns[0]
    adj_col = "Adj Close" if "Adj Close" in raw.columns else "Close"
    close_s = pd.to_numeric(raw["Close"], errors="coerce")
    vol_s = pd.to_numeric(raw["Volume"], errors="coerce").fillna(0.0)

    frame = pd.DataFrame(
        {
            "ticker": ticker_upper,
            "trade_date": raw[date_col],
            "open_price": pd.to_numeric(raw["Open"], errors="coerce"),
            "high_price": pd.to_numeric(raw["High"], errors="coerce"),
            "low_price": pd.to_numeric(raw["Low"], errors="coerce"),
            "close_price": close_s,
            "adj_close_price": pd.to_numeric(raw[adj_col], errors="coerce"),
            "volume": vol_s,
            "turnover": (close_s * vol_s).fillna(0.0),
            "data_source": f"yfinance:{yf_symbol}",
        }
    )
    result = _validate_and_finalize_equity_df(frame, ticker=ticker_upper)
    logger.info(
        "Fetched %d rows for %s from yfinance:%s (%s -> %s).",
        len(result),
        ticker_upper,
        yf_symbol,
        result["trade_date"].min(),
        result["trade_date"].max(),
    )
    return result


def fetch_all_vn_equities(
    features_config_path: str = "features_config.yaml",
    tickers: list[str] | None = None,
) -> dict[str, Path]:
    """Fetch/load HPG, HSG, NKG, and VNINDEX and save standardized CSVs under ``data/raw/``.

    Args:
        features_config_path: Path or filename of features YAML config.
        tickers: Optional subset of equity tickers to fetch (e.g. ``["HPG", "HSG"]``).
            Defaults to all tickers configured in ``features_config.yaml``.

    Returns:
        Mapping from ticker symbol to output CSV path.
    """
    cfg = load_yaml_config(features_config_path)
    uni = cfg["data_universe"]
    import_dir = resolve_project_path(uni.get("import_dir", "data/import"))
    raw_dir = resolve_project_path(uni.get("raw_dir", "data/raw"))
    raw_dir.mkdir(parents=True, exist_ok=True)

    start_date = str(uni.get("macro_pre_buffer_start", "2017-12-15"))
    end_date = str(uni.get("end_date", "2026-06-30"))
    configured_tickers = [str(t).strip().upper() for t in uni["equity_tickers"]]
    target_tickers = (
        [str(t).strip().upper() for t in tickers] if tickers is not None else configured_tickers
    )

    meta_path = raw_dir / "equities_sources_metadata.json"
    metadata: dict[str, dict[str, Any]] = {}
    if tickers is not None and meta_path.exists():
        metadata = json.loads(meta_path.read_text(encoding="utf-8"))

    output_paths: dict[str, Path] = {}

    for ticker in target_tickers:
        if ticker == "HPG":
            df = load_cafef_excel_dir(import_dir, ticker="HPG")
        elif ticker in ("HSG", "NKG"):
            try:
                df = fetch_vndirect_equity(ticker, start_date=start_date, end_date=end_date)
            except Exception as exc:  # noqa: BLE001
                logger.warning("VNDIRECT failed for %s (%s); trying yfinance fallback.", ticker, exc)
                df = fetch_yfinance_equity(
                    ticker, yf_symbol=f"{ticker}.VN", start_date=start_date, end_date=end_date
                )
        elif ticker == "VNINDEX":
            df = fetch_vndirect_equity(
                ticker, start_date=start_date, end_date=end_date, is_index=True
            )
        else:
            df = fetch_vndirect_equity(ticker, start_date=start_date, end_date=end_date)

        out_csv = raw_dir / f"equity_{ticker}.csv"
        df.to_csv(out_csv, index=False)
        output_paths[ticker] = out_csv
        metadata[ticker] = {
            "ticker": ticker,
            "rows": len(df),
            "first_date": str(df["trade_date"].min()),
            "last_date": str(df["trade_date"].max()),
            "data_source": str(df["data_source"].iloc[0]),
            "min_adj_close": float(df["adj_close_price"].min()),
            "max_adj_close": float(df["adj_close_price"].max()),
        }
        logger.info("Saved %s (%d rows) -> %s", ticker, len(df), out_csv)

    meta_path.write_text(json.dumps(metadata, indent=2, ensure_ascii=False), encoding="utf-8")
    logger.info("Saved equity metadata -> %s", meta_path)
    return output_paths


def build_arg_parser() -> argparse.ArgumentParser:
    """Build CLI argument parser for Phase 1 Task T1.2 Vietnamese equities fetcher."""
    parser = argparse.ArgumentParser(
        description="Run Phase 1 Task T1.2: fetch Vietnamese equities (HPG, HSG, NKG, VNINDEX)."
    )
    parser.add_argument(
        "--config",
        type=str,
        default="features_config.yaml",
        help="YAML config filename under configs/ or path (default: features_config.yaml).",
    )
    parser.add_argument(
        "--ticker",
        type=str,
        nargs="+",
        default=None,
        help="Optional ticker(s) to fetch (e.g. --ticker HPG or --ticker HSG NKG).",
    )
    return parser


def main(argv: list[str] | None = None) -> None:
    """CLI entrypoint for Task T1.2 Vietnamese equities fetcher."""
    args = build_arg_parser().parse_args(argv)
    set_global_seed(GLOBAL_SEED)
    fetch_all_vn_equities(features_config_path=args.config, tickers=args.ticker)


if __name__ == "__main__":
    main()
