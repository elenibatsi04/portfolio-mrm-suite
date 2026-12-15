"""Daily 1-day Value-at-Risk (VaR) and Expected Shortfall (ES) engines.

Implements three competing risk models:
  1. historical_250d : Rolling empirical quantile & tail mean
  2. garch_1_1       : Parametric GARCH(1,1) with Student-t innovations
  3. fhs             : Filtered Historical Simulation (GARCH vol + empirical residuals)

Persists out-of-sample forecasts and breach flags to `var_forecasts` in DuckDB.

Run from project root:
    python -m src.risk_models
"""

from __future__ import annotations

import argparse
import logging
from datetime import datetime, timezone
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
from arch import arch_model
from scipy import stats

from src.ingest import latest_prices

log = logging.getLogger("mrm.risk_models")

ROOT = Path(__file__).resolve().parents[1]
DB_PATH = ROOT / "data" / "mrm.duckdb"
SCHEMA_PATH = ROOT / "sql" / "schema.sql"

DEFAULT_WEIGHTS: dict[str, float] = {
    "SPY": 0.30,
    "QQQ": 0.15,
    "EFA": 0.10,
    "TLT": 0.20,
    "LQD": 0.10,
    "HYG": 0.05,
    "GLD": 0.10,
}


def _connect() -> duckdb.DuckDBPyConnection:
    try:
        from src.db import get_connection  # type: ignore

        return get_connection()
    except Exception:
        DB_PATH.parent.mkdir(parents=True, exist_ok=True)
        con = duckdb.connect(str(DB_PATH))
        if SCHEMA_PATH.exists():
            con.execute(SCHEMA_PATH.read_text()).fetchall()
        return con


def _now() -> datetime:
    return datetime.now(timezone.utc).replace(tzinfo=None, microsecond=0)


def compute_portfolio_returns(
    prices: pd.DataFrame,
    weights: dict[str, float] = DEFAULT_WEIGHTS,
) -> tuple[pd.Series, pd.DataFrame]:
    """Compute daily asset log returns and weighted portfolio returns."""
    missing = [t for t in weights if t not in prices.columns]
    if missing:
        raise ValueError(f"Missing required tickers in database: {missing}")

    sub = prices[list(weights.keys())].dropna()
    asset_returns = np.log(sub / sub.shift(1)).dropna()
    w = np.array([weights[t] for t in asset_returns.columns], dtype=float)
    w = w / w.sum()

    port_ret = pd.Series(asset_returns.to_numpy() @ w, index=asset_returns.index, name="portfolio_return")
    return port_ret, asset_returns


def _historical_var_es(window: np.ndarray, alpha: float) -> tuple[float, float]:
    """Non-parametric empirical quantile and tail mean (returns signed negative loss)."""
    q = float(np.quantile(window, alpha))
    tail = window[window <= q]
    es = float(tail.mean()) if len(tail) > 0 else q
    return q, es


def _garch_var_es(
    window: np.ndarray,
    alpha: float,
    refit_params: dict | None = None,
) -> tuple[float, float, dict, float, np.ndarray]:
    """Fit GARCH(1,1)-t on percentage returns and forecast 1-step VaR & ES."""
    scaled = window * 100.0
    am = arch_model(scaled, mean="Zero", vol="GARCH", p=1, q=1, dist="t", rescale=False)

    if refit_params is None:
        res = am.fit(disp="off", show_warning=False)
        params = res.params.to_dict()
        cond_vol = res.conditional_volatility
    else:
        res = am.fix(pd.Series(refit_params))
        params = refit_params
        cond_vol = res.conditional_volatility

    fcast = res.forecast(horizon=1, reindex=False)
    next_sigma = float(np.sqrt(fcast.variance.iloc[-1, 0])) / 100.0

    nu = max(float(params.get("nu", 8.0)), 2.05)
    scale_std = np.sqrt((nu - 2.0) / nu)
    t_quantile = float(stats.t.ppf(alpha, df=nu)) * scale_std

    # Analytical Expected Shortfall for standardized Student-t
    t_raw = float(stats.t.ppf(alpha, df=nu))
    pdf_val = float(stats.t.pdf(t_raw, df=nu))
    es_std = -((nu + t_raw**2) / (nu - 1.0)) * (pdf_val / alpha) * scale_std

    var_est = next_sigma * t_quantile
    es_est = next_sigma * es_std

    std_resid = (scaled / np.maximum(cond_vol, 1e-8))
    return var_est, es_est, params, next_sigma, std_resid


def generate_forecasts(
    port_returns: pd.Series,
    window: int = 250,
    confidence_level: float = 0.99,
    refit_every: int = 20,
) -> pd.DataFrame:
    """Walk-forward rolling VaR and ES forecasts with zero look-ahead bias."""
    alpha = 1.0 - confidence_level
    vals = port_returns.to_numpy()
    dates = port_returns.index

    if len(vals) <= window:
        raise ValueError(f"Need > {window} return observations, got {len(vals)}")

    records: list[dict] = []
    cached_params: dict | None = None

    for i in range(window, len(vals)):
        hist = vals[i - window : i]
        fcast_date = dates[i]
        realized = float(vals[i])

        # 1. Historical Simulation
        h_var, h_es = _historical_var_es(hist, alpha)
        records.append({
            "forecast_date": fcast_date,
            "model_name": "historical_250d",
            "confidence_level": confidence_level,
            "var_estimate": h_var,
            "es_estimate": min(h_es, h_var),
            "realized_return": realized,
            "is_breach": bool(realized < h_var),
        })

        # 2. Parametric GARCH(1,1) + 3. Filtered Historical Simulation (FHS)
        if (i - window) % refit_every == 0 or cached_params is None:
            cached_params = None

        g_var, g_es, cached_params, next_sigma, std_resid = _garch_var_es(
            hist, alpha, refit_params=cached_params
        )
        records.append({
            "forecast_date": fcast_date,
            "model_name": "garch_1_1",
            "confidence_level": confidence_level,
            "var_estimate": g_var,
            "es_estimate": min(g_es, g_var),
            "realized_return": realized,
            "is_breach": bool(realized < g_var),
        })

        fhs_q, fhs_es = _historical_var_es(std_resid * next_sigma, alpha)
        records.append({
            "forecast_date": fcast_date,
            "model_name": "fhs",
            "confidence_level": confidence_level,
            "var_estimate": fhs_q,
            "es_estimate": min(fhs_es, fhs_q),
            "realized_return": realized,
            "is_breach": bool(realized < fhs_q),
        })

    return pd.DataFrame(records)


def save_forecasts(con: duckdb.DuckDBPyConnection, forecasts: pd.DataFrame, run_ts: datetime) -> int:
    stage = forecasts.assign(run_timestamp=run_ts)
    con.register("_stage_var", stage)
    try:
        con.execute("""
            INSERT INTO var_forecasts (
                forecast_date, model_name, confidence_level,
                var_estimate, es_estimate, realized_return, is_breach, run_timestamp
            )
            SELECT
                forecast_date, model_name, confidence_level,
                var_estimate, es_estimate, realized_return, is_breach, run_timestamp
            FROM _stage_var
        """).fetchall()
    finally:
        con.unregister("_stage_var")
    return len(stage)


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description="Run rolling VaR and Expected Shortfall models")
    p.add_argument("--window", type=int, default=250)
    p.add_argument("--confidence", type=float, default=0.99)
    p.add_argument("--refit-every", type=int, default=20, help="Re-estimate GARCH parameters every N days")
    args = p.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    con = _connect()
    try:
        prices = latest_prices(con)
        port_ret, _ = compute_portfolio_returns(prices)
        log.info("Computing walk-forward VaR/ES across %d trading days...", len(port_ret) - args.window)

        forecasts = generate_forecasts(
            port_ret,
            window=args.window,
            confidence_level=args.confidence,
            refit_every=args.refit_every,
        )
        run_ts = _now()
        n = save_forecasts(con, forecasts, run_ts)
        log.info("Saved %d forecast rows to var_forecasts (run_timestamp=%s)", n, run_ts)

        summary = (
            forecasts.groupby("model_name")
            .agg(
                days=("is_breach", "count"),
                breaches=("is_breach", "sum"),
                breach_rate=("is_breach", "mean"),
                avg_var=("var_estimate", "mean"),
                avg_es=("es_estimate", "mean"),
            )
            .reset_index()
        )
        print("\n", summary.to_string(index=False))
    finally:
        con.close()


if __name__ == "__main__":
    main()