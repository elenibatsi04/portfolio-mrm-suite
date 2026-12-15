"""Regulatory Value-at-Risk backtesting and Model Risk Management (MRM) audit engine.

Evaluates the latest forecast run in `var_forecasts` across three regulatory checks:
  1. Basel Traffic Light classification (GREEN / YELLOW / RED)
  2. Kupiec Proportion of Failures (POF) unconditional coverage test
  3. Christoffersen Markov independence test (detects breach clustering)

Persists audit results into `audit_logs` in DuckDB.

Run from project root:
    python -m src.backtest
    python -m src.backtest --window-days 250
"""

from __future__ import annotations

import argparse
import logging
import uuid
from datetime import datetime, timezone
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
from scipy import stats

log = logging.getLogger("mrm.backtest")

ROOT = Path(__file__).resolve().parents[1]
DB_PATH = ROOT / "data" / "mrm.duckdb"
SCHEMA_PATH = ROOT / "sql" / "schema.sql"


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


def basel_traffic_light(breaches: int, n_obs: int) -> tuple[str, int]:
    """Assign Basel Traffic Light zone using a 250-day equivalent breach count."""
    if n_obs <= 0:
        raise ValueError("n_obs must be positive")
    scaled_250 = int(round(breaches * (250.0 / n_obs)))
    if scaled_250 <= 4:
        return "GREEN", scaled_250
    if scaled_250 <= 9:
        return "YELLOW", scaled_250
    return "RED", scaled_250


def kupiec_pof_test(breaches: int, n_obs: int, alpha: float = 0.01) -> tuple[float, float]:
    """Kupiec (1995) Proportion of Failures likelihood-ratio test (chi2, df=1)."""
    if n_obs <= 0:
        raise ValueError("n_obs must be positive")
    if not (0.0 < alpha < 1.0):
        raise ValueError("alpha must be between 0 and 1")

    x = breaches
    n = n_obs
    p_hat = x / n

    if x == 0:
        lr_pof = -2.0 * (n * np.log(1.0 - alpha))
    elif x == n:
        lr_pof = -2.0 * (n * np.log(alpha))
    else:
        log_l0 = (n - x) * np.log(1.0 - alpha) + x * np.log(alpha)
        log_l1 = (n - x) * np.log(1.0 - p_hat) + x * np.log(p_hat)
        lr_pof = max(0.0, -2.0 * (log_l0 - log_l1))

    p_value = float(1.0 - stats.chi2.cdf(lr_pof, df=1))
    return float(lr_pof), p_value


def christoffersen_independence_test(breach_series: np.ndarray) -> tuple[float, float]:
    """Christoffersen (1998) Markov independence test for breach clustering (chi2, df=1)."""
    b = np.asarray(breach_series, dtype=int)
    if len(b) < 2:
        return 0.0, 1.0

    b_prev = b[:-1]
    b_curr = b[1:]

    n00 = int(np.sum((b_prev == 0) & (b_curr == 0)))
    n01 = int(np.sum((b_prev == 0) & (b_curr == 1)))
    n10 = int(np.sum((b_prev == 1) & (b_curr == 0)))
    n11 = int(np.sum((b_prev == 1) & (b_curr == 1)))

    # If there are no transitions into or out of breach states, clustering cannot be rejected
    if (n01 + n11) == 0 or (n00 + n10) == 0 or (n10 + n11) == 0 or (n00 + n01) == 0:
        return 0.0, 1.0

    pi_0 = n01 / (n00 + n01)
    pi_1 = n11 / (n10 + n11)
    pi = (n01 + n11) / (n00 + n01 + n10 + n11)

    def _safe_term(count: int, prob: float) -> float:
        return count * np.log(prob) if count > 0 and prob > 0 else 0.0

    log_l_ind = (
        _safe_term(n00, 1.0 - pi)
        + _safe_term(n01, pi)
        + _safe_term(n10, 1.0 - pi)
        + _safe_term(n11, pi)
    )
    log_l_markov = (
        _safe_term(n00, 1.0 - pi_0)
        + _safe_term(n01, pi_0)
        + _safe_term(n10, 1.0 - pi_1)
        + _safe_term(n11, pi_1)
    )

    lr_ind = max(0.0, -2.0 * (log_l_ind - log_l_markov))
    p_value = float(1.0 - stats.chi2.cdf(lr_ind, df=1))
    return float(lr_ind), p_value


def load_latest_forecasts(
    con: duckdb.DuckDBPyConnection,
    window_days: int | None = None,
) -> pd.DataFrame:
    """Fetch the most recent forecast batch per model from `var_forecasts`."""
    df = con.execute("""
        SELECT
            forecast_date,
            model_name,
            confidence_level,
            var_estimate,
            es_estimate,
            realized_return,
            is_breach,
            run_timestamp
        FROM var_forecasts
        QUALIFY row_number() OVER (
            PARTITION BY forecast_date, model_name, confidence_level
            ORDER BY run_timestamp DESC
        ) = 1
        ORDER BY model_name, forecast_date
    """).df()

    if df.empty:
        raise RuntimeError("No rows found in var_forecasts. Run `python -m src.risk_models` first.")

    if window_days is not None:
        df = df.groupby("model_name", group_keys=False).tail(window_days)

    return df


def evaluate_models(forecasts: pd.DataFrame, significance: float = 0.05) -> pd.DataFrame:
    """Run Kupiec, Christoffersen, and Basel Traffic Light audits for every model."""
    audit_rows: list[dict] = []
    run_ts = _now()

    for (model_name, conf_level), grp in forecasts.groupby(["model_name", "confidence_level"]):
        grp = grp.sort_values("forecast_date")
        n_obs = len(grp)
        breaches = int(grp["is_breach"].sum())
        alpha = round(1.0 - float(conf_level), 6)

        zone, scaled_250 = basel_traffic_light(breaches, n_obs)
        lr_pof, pof_pval = kupiec_pof_test(breaches, n_obs, alpha=alpha)
        lr_ind, ind_pval = christoffersen_independence_test(grp["is_breach"].to_numpy())

        passed = bool((zone != "RED") and (pof_pval >= significance) and (ind_pval >= significance))
        note = (
            f"conf={conf_level:.2%}, breach_rate={breaches / n_obs:.2%}, "
            f"250d_equiv={scaled_250}, LR_POF={lr_pof:.3f}, LR_IND={lr_ind:.3f}"
        )

        audit_rows.append({
            "audit_id": str(uuid.uuid4()),
            "run_timestamp": run_ts,
            "model_name": str(model_name),
            "window_start": pd.to_datetime(grp["forecast_date"].min()).date(),
            "window_end": pd.to_datetime(grp["forecast_date"].max()).date(),
            "total_observations": n_obs,
            "breach_count": breaches,
            "basel_zone": zone,
            "kupiec_pof_pvalue": round(pof_pval, 6),
            "christoffersen_ind_pvalue": round(ind_pval, 6),
            "passed_governance": passed,
            "notes": note,
        })

    return pd.DataFrame(audit_rows)


def save_audit_logs(con: duckdb.DuckDBPyConnection, audits: pd.DataFrame) -> int:
    con.register("_stage_audits", audits)
    try:
        con.execute("""
            INSERT INTO audit_logs (
                audit_id, run_timestamp, model_name, window_start, window_end,
                total_observations, breach_count, basel_zone,
                kupiec_pof_pvalue, christoffersen_ind_pvalue, passed_governance, notes
            )
            SELECT
                audit_id, run_timestamp, model_name, window_start, window_end,
                total_observations, breach_count, basel_zone,
                kupiec_pof_pvalue, christoffersen_ind_pvalue, passed_governance, notes
            FROM _stage_audits
        """).fetchall()
    finally:
        con.unregister("_stage_audits")
    return len(audits)


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description="Run regulatory VaR backtesting and log audit results")
    p.add_argument(
        "--window-days",
        type=int,
        default=None,
        help="Optional trailing trading days to audit (e.g., 250 for standard 1-year Basel window)",
    )
    p.add_argument("--significance", type=float, default=0.05)
    args = p.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    con = _connect()
    try:
        forecasts = load_latest_forecasts(con, window_days=args.window_days)
        audits = evaluate_models(forecasts, significance=args.significance)
        n = save_audit_logs(con, audits)
        log.info("Logged %d regulatory audit records to `audit_logs`", n)

        cols = [
            "model_name",
            "window_start",
            "window_end",
            "total_observations",
            "breach_count",
            "basel_zone",
            "kupiec_pof_pvalue",
            "christoffersen_ind_pvalue",
            "passed_governance",
        ]
        print("\n=== REGULATORY MRM AUDIT SCORECARD ===")
        print(audits[cols].to_string(index=False))
    finally:
        con.close()


if __name__ == "__main__":
    main()