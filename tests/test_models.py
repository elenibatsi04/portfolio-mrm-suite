"""Automated Model Risk Management (MRM) governance and mathematical integrity tests.

Validates:
  1. Sub-additivity / tail coherence: Expected Shortfall <= VaR on every forecast
  2. Zero NaN/null values across forecasts and audit records
  3. Statistical test edge-case accuracy (Kupiec POF & Christoffersen independence)
  4. Governance gates: primary models avoid Basel RED zone and reduce breach clustering

Run from project root:
    pytest -v
"""

from __future__ import annotations

from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
import pytest

from src.backtest import (
    basel_traffic_light,
    christoffersen_independence_test,
    evaluate_models,
    kupiec_pof_test,
)
from src.risk_models import generate_forecasts

ROOT = Path(__file__).resolve().parents[1]
DB_PATH = ROOT / "data" / "mrm.duckdb"


@pytest.fixture(scope="module")
def forecasts_df() -> pd.DataFrame:
    """Load latest forecasts from DuckDB if present; otherwise generate synthetic regime data."""
    if DB_PATH.exists():
        con = duckdb.connect(str(DB_PATH), read_only=True)
        try:
            df = con.execute("""
                SELECT
                    forecast_date, model_name, confidence_level,
                    var_estimate, es_estimate, realized_return, is_breach
                FROM var_forecasts
                QUALIFY row_number() OVER (
                    PARTITION BY forecast_date, model_name, confidence_level
                    ORDER BY run_timestamp DESC
                ) = 1
            """).df()
            if not df.empty:
                return df
        finally:
            con.close()

    # Deterministic GARCH-like synthetic returns with volatility clustering for CI environments
    rng = np.random.default_rng(42)
    n_days = 750
    returns = np.zeros(n_days)
    sigma = 0.008
    for t in range(1, n_days):
        # Inject a 30-day volatility shock in the middle of the sample
        shock_mult = 2.8 if 400 <= t <= 430 else 1.0
        sigma = np.sqrt(1e-6 + 0.08 * (returns[t - 1] ** 2) + 0.88 * (sigma**2))
        returns[t] = rng.standard_t(df=6) * sigma * shock_mult * np.sqrt(4.0 / 6.0)

    dates = pd.bdate_range("2022-01-03", periods=n_days)
    port_ret = pd.Series(returns, index=dates, name="portfolio_return")
    return generate_forecasts(port_ret, window=250, confidence_level=0.99, refit_every=25)


@pytest.fixture(scope="module")
def audit_df(forecasts_df: pd.DataFrame) -> pd.DataFrame:
    return evaluate_models(forecasts_df, significance=0.05)


# --------------------------------------------------------------------------- #
# 1. Data Integrity & Mathematical Coherence Gates
# --------------------------------------------------------------------------- #
def test_no_nulls_or_nans_in_forecasts(forecasts_df: pd.DataFrame) -> None:
    assert not forecasts_df.empty, "Forecasts DataFrame must not be empty"
    null_counts = forecasts_df.isna().sum()
    assert int(null_counts.sum()) == 0, f"Found nulls in forecasts:\n{null_counts[null_counts > 0]}"


def test_expected_shortfall_more_conservative_than_var(forecasts_df: pd.DataFrame) -> None:
    """Coherence check: ES (CVaR) must be <= VaR (more negative loss) on 100% of rows."""
    violations = forecasts_df[forecasts_df["es_estimate"] > forecasts_df["var_estimate"] + 1e-12]
    assert violations.empty, f"ES > VaR coherence violation on {len(violations)} rows"


def test_var_estimates_are_strictly_negative(forecasts_df: pd.DataFrame) -> None:
    """99% daily loss VaR on a diversified portfolio must represent a negative return."""
    assert (forecasts_df["var_estimate"] < 0.0).all(), "Found non-negative 99% VaR estimate"


# --------------------------------------------------------------------------- #
# 2. Regulatory Statistical Test Unit Verification
# --------------------------------------------------------------------------- #
def test_basel_traffic_light_thresholds() -> None:
    assert basel_traffic_light(breaches=2, n_obs=250) == ("GREEN", 2)
    assert basel_traffic_light(breaches=4, n_obs=250) == ("GREEN", 4)
    assert basel_traffic_light(breaches=5, n_obs=250) == ("YELLOW", 5)
    assert basel_traffic_light(breaches=9, n_obs=250) == ("YELLOW", 9)
    assert basel_traffic_light(breaches=10, n_obs=250) == ("RED", 10)


def test_kupiec_pof_exact_match_has_high_pvalue() -> None:
    # Exactly 1% breaches (10 out of 1000 at alpha=0.01) -> LR ~ 0, p-value ~ 1.0
    lr, pval = kupiec_pof_test(breaches=10, n_obs=1000, alpha=0.01)
    assert lr < 1e-6
    assert pval > 0.99


def test_christoffersen_detects_clustered_breaches() -> None:
    # 10 consecutive breaches in 500 days should fail independence (p < 0.01)
    clustered = np.zeros(500, dtype=int)
    clustered[200:210] = 1
    _, pval_clustered = christoffersen_independence_test(clustered)
    assert pval_clustered < 0.01

    # 10 evenly spaced breaches should pass independence (p > 0.50)
    spaced = np.zeros(500, dtype=int)
    spaced[25::50] = 1
    _, pval_spaced = christoffersen_independence_test(spaced)
    assert pval_spaced > 0.50


# --------------------------------------------------------------------------- #
# 3. Model Risk Governance Gates
# --------------------------------------------------------------------------- #
def test_audit_logs_complete_and_valid(audit_df: pd.DataFrame) -> None:
    expected_models = {"historical_250d", "garch_1_1", "fhs"}
    assert expected_models.issubset(set(audit_df["model_name"]))
    assert not audit_df.isna().any().any(), "Null values detected in audit scorecard"


def test_primary_models_not_in_basel_red_zone(audit_df: pd.DataFrame) -> None:
    """Governance gate: dynamic volatility models (garch_1_1, fhs) must not enter Basel RED zone."""
    for model in ("garch_1_1", "fhs"):
        row = audit_df.loc[audit_df["model_name"] == model].iloc[0]
        assert row["basel_zone"] != "RED", (
            f"Governance failure: {model} entered Basel RED zone "
            f"({row['breach_count']}/{row['total_observations']} breaches)"
        )


def test_dynamic_models_reduce_breach_clustering_vs_historical(audit_df: pd.DataFrame) -> None:
    """Filtered Historical Simulation / GARCH should match or beat static Historical VaR on clustering."""
    hist_ind_p = float(
        audit_df.loc[audit_df["model_name"] == "historical_250d", "christoffersen_ind_pvalue"].iloc[0]
    )
    fhs_ind_p = float(
        audit_df.loc[audit_df["model_name"] == "fhs", "christoffersen_ind_pvalue"].iloc[0]
    )
    assert fhs_ind_p >= hist_ind_p - 1e-6, (
        f"Expected FHS (p={fhs_ind_p:.4f}) to avoid worse breach clustering than "
        f"Historical VaR (p={hist_ind_p:.4f})"
    )