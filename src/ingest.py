"""Market and macro data ingestion for portfolio-mrm-suite.

Pulls daily OHLCV from Yahoo Finance (yfinance) and macro/stress series from
FRED (public CSV endpoint, no API key) into DuckDB.

Both target tables are point-in-time versioned: the primary key includes
ingestion_timestamp, so nothing is ever overwritten. Each run stamps its rows
with one timestamp and inserts only rows that are new or whose values differ
from the latest stored version. That keeps re-runs cheap and still preserves
the history of revisions (for example, adj_close restated after a dividend).

Run from the project root:

    python -m src.ingest
    python -m src.ingest --start 2015-01-01 --tickers SPY QQQ TLT GLD
"""

from __future__ import annotations

import argparse
import logging
from datetime import datetime, timezone
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
import yfinance as yf

log = logging.getLogger("mrm.ingest")

ROOT = Path(__file__).resolve().parents[1]
DB_PATH = ROOT / "data" / "mrm.duckdb"
SCHEMA_PATH = ROOT / "sql" / "schema.sql"

DEFAULT_TICKERS = ["SPY", "QQQ", "IWM", "EFA", "EEM", "TLT", "LQD", "HYG", "GLD", "USO"]
DEFAULT_START = "2010-01-01"

FRED_SERIES = {
    "VIXCLS": "CBOE Volatility Index",
    "DGS10": "10-Year Treasury yield",
    "DGS2": "2-Year Treasury yield",
    "BAMLH0A0HYM2": "ICE BofA US High Yield OAS",
    "DTWEXBGS": "Broad trade-weighted US dollar index",
    "DCOILWTICO": "WTI crude oil price",
}
FRED_URL = "https://fred.stlouisfed.org/graph/fredgraph.csv?id={sid}&cosd={start}"

PRICE_COLS = ["ticker", "market_date", "open", "high", "low", "close", "adj_close", "volume"]
PRICE_VALUES = ["open", "high", "low", "close", "adj_close", "volume"]


def _connect() -> duckdb.DuckDBPyConnection:
    """Use src.db when it exists, otherwise open the file and apply schema.sql."""
    try:
        from src.db import get_connection  # type: ignore

        return get_connection()
    except Exception as exc:
        log.warning("src.db.get_connection unavailable (%s); opening %s directly", exc, DB_PATH)
        DB_PATH.parent.mkdir(parents=True, exist_ok=True)
        con = duckdb.connect(str(DB_PATH))
        if SCHEMA_PATH.exists():
            con.execute(SCHEMA_PATH.read_text()).fetchall()
        return con


def _now() -> datetime:
    return datetime.now(timezone.utc).replace(tzinfo=None, microsecond=0)


def _scalar(con, sql: str, params=None):
    """Run a query and fully consume the result so the connection is free afterwards.

    fetchone() leaves the result open on the connection, which makes the next
    statement fail with "Resource In Use". fetchall() drains it.
    """
    return con.execute(sql, params or []).fetchall()[0][0]


# --------------------------------------------------------------------------- #
# Fetching
# --------------------------------------------------------------------------- #
def fetch_prices(tickers: list[str], start: str, end: str | None = None) -> pd.DataFrame:
    """Download unadjusted OHLC, adjusted close and volume as a long frame."""
    raw = yf.download(
        tickers,
        start=start,
        end=end,
        auto_adjust=False,
        progress=False,
        group_by="column",
        threads=True,
    )
    if raw.empty:
        raise RuntimeError("yfinance returned no data")

    if not isinstance(raw.columns, pd.MultiIndex):  # older versions, single ticker
        raw.columns = pd.MultiIndex.from_product([raw.columns, [tickers[0]]])

    frames = []
    for t in tickers:
        if t not in raw.columns.get_level_values(1):
            log.warning("no data returned for %s", t)
            continue
        sub = raw.xs(t, level=1, axis=1).rename(
            columns={"Open": "open", "High": "high", "Low": "low", "Close": "close",
                     "Adj Close": "adj_close", "Volume": "volume"}
        )
        sub = sub.dropna(subset=["adj_close"])
        sub = sub[sub["adj_close"] > 0]
        sub["ticker"] = t
        sub["market_date"] = pd.to_datetime(sub.index).date
        frames.append(sub.reset_index(drop=True))

    if not frames:
        raise RuntimeError("no usable price rows after cleaning")

    out = pd.concat(frames, ignore_index=True)
    out["volume"] = out["volume"].fillna(0).astype("int64")
    return out[PRICE_COLS]


def fetch_fred(series_id: str, start: str) -> pd.DataFrame:
    df = pd.read_csv(FRED_URL.format(sid=series_id, start=start), na_values=["."])
    df.columns = ["observation_date", "value"]
    df["observation_date"] = pd.to_datetime(df["observation_date"]).dt.date
    df["value"] = pd.to_numeric(df["value"], errors="coerce")
    df = df.dropna(subset=["value"])
    df["series_id"] = series_id
    return df[["series_id", "observation_date", "value"]]


# --------------------------------------------------------------------------- #
# Checks
# --------------------------------------------------------------------------- #
def quality_report(prices: pd.DataFrame) -> list[str]:
    """Warnings only; nothing here blocks the load."""
    issues = []
    if prices.duplicated(["ticker", "market_date"]).any():
        issues.append("duplicate (ticker, market_date) rows in download")
    bad_ohlc = prices[(prices["high"] < prices["low"]) | (prices["close"] <= 0)]
    if not bad_ohlc.empty:
        issues.append(f"{len(bad_ohlc)} rows with high < low or non-positive close")
    wide = prices.pivot(index="market_date", columns="ticker", values="adj_close").sort_index()
    moves = np.log(wide / wide.shift(1)).abs().stack()
    big = moves[moves > 0.25]
    if not big.empty:
        names = ", ".join(sorted({t for _, t in big.index}))
        issues.append(f"{len(big)} daily moves above 25% ({names}); check for bad prints or splits")
    counts = prices.groupby("ticker")["market_date"].count()
    thin = counts[counts < 0.8 * counts.max()]
    if not thin.empty:
        issues.append("short history: " + ", ".join(f"{t} ({n})" for t, n in thin.items()))
    return issues


# --------------------------------------------------------------------------- #
# Loading (append-only, new or changed rows)
# --------------------------------------------------------------------------- #
def load_prices(con, df: pd.DataFrame, run_ts: datetime) -> int:
    stage = df.assign(ingestion_timestamp=run_ts)
    con.register("_stage_prices", stage)
    changed = " OR ".join(f"ROUND(p.{c}, 6) IS DISTINCT FROM ROUND(s.{c}, 6)" for c in PRICE_VALUES)
    cols = ", ".join(PRICE_COLS + ["ingestion_timestamp"])
    s_cols = ", ".join(f"s.{c}" for c in PRICE_COLS + ["ingestion_timestamp"])
    before = _scalar(con, "SELECT count(*) FROM prices")
    try:
        con.execute(f"""
            INSERT INTO prices ({cols})
            SELECT {s_cols}
            FROM _stage_prices s
            LEFT JOIN (
                SELECT * FROM prices
                QUALIFY row_number() OVER (
                    PARTITION BY ticker, market_date ORDER BY ingestion_timestamp DESC) = 1
            ) p ON p.ticker = s.ticker AND p.market_date = s.market_date
            WHERE p.ticker IS NULL OR {changed}
        """).fetchall()
    finally:
        con.unregister("_stage_prices")
    return _scalar(con, "SELECT count(*) FROM prices") - before


def load_macro(con, df: pd.DataFrame, run_ts: datetime) -> int:
    stage = df.assign(ingestion_timestamp=run_ts)
    con.register("_stage_macro", stage)
    before = _scalar(con, "SELECT count(*) FROM macro_indicators")
    try:
        con.execute("""
            INSERT INTO macro_indicators (series_id, observation_date, value, ingestion_timestamp)
            SELECT s.series_id, s.observation_date, s.value, s.ingestion_timestamp
            FROM _stage_macro s
            LEFT JOIN (
                SELECT * FROM macro_indicators
                QUALIFY row_number() OVER (
                    PARTITION BY series_id, observation_date ORDER BY ingestion_timestamp DESC) = 1
            ) m ON m.series_id = s.series_id AND m.observation_date = s.observation_date
            WHERE m.series_id IS NULL OR ROUND(m.value, 6) IS DISTINCT FROM ROUND(s.value, 6)
        """).fetchall()
    finally:
        con.unregister("_stage_macro")
    return _scalar(con, "SELECT count(*) FROM macro_indicators") - before


# --------------------------------------------------------------------------- #
# Read helpers for risk_models.py, backtest.py and stress_test.py
# --------------------------------------------------------------------------- #
def latest_prices(con, as_of: datetime | None = None) -> pd.DataFrame:
    """Wide adj_close frame using the latest version known at `as_of` (default: now)."""
    cutoff = as_of or datetime(9999, 12, 31)
    return con.execute("""
        SELECT ticker, market_date, adj_close FROM prices
        WHERE ingestion_timestamp <= ?
        QUALIFY row_number() OVER (
            PARTITION BY ticker, market_date ORDER BY ingestion_timestamp DESC) = 1
    """, [cutoff]).df().pivot(index="market_date", columns="ticker", values="adj_close").sort_index()


def latest_macro(con, as_of: datetime | None = None) -> pd.DataFrame:
    cutoff = as_of or datetime(9999, 12, 31)
    return con.execute("""
        SELECT series_id, observation_date, value FROM macro_indicators
        WHERE ingestion_timestamp <= ?
        QUALIFY row_number() OVER (
            PARTITION BY series_id, observation_date ORDER BY ingestion_timestamp DESC) = 1
    """, [cutoff]).df().pivot(index="observation_date", columns="series_id", values="value").sort_index()


# --------------------------------------------------------------------------- #
def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description="Ingest market and macro data into DuckDB")
    p.add_argument("--tickers", nargs="+", default=DEFAULT_TICKERS)
    p.add_argument("--start", default=DEFAULT_START)
    p.add_argument("--end", default=None)
    p.add_argument("--skip-macro", action="store_true")
    args = p.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    run_ts = _now()
    con = _connect()
    try:
        prices = fetch_prices(args.tickers, args.start, args.end)
        for msg in quality_report(prices):
            log.warning("quality: %s", msg)
        log.info("prices: %d new or revised rows", load_prices(con, prices, run_ts))

        if not args.skip_macro:
            for sid in FRED_SERIES:
                try:
                    n = load_macro(con, fetch_fred(sid, args.start), run_ts)
                    log.info("macro %s: %d new or revised rows", sid, n)
                except Exception as exc:  # one bad series should not stop the rest
                    log.error("macro %s failed: %s", sid, exc)
    finally:
        con.close()


if __name__ == "__main__":
    main()