"""Historical crisis replay and macro-factor synthetic stress testing.

Evaluates portfolio resilience under:
  1. Historical crisis windows (COVID-19 crash, 2022 rate shock, 2011 downgrade)
  2. Macro-factor sensitivity shocks calibrated via FRED stress series
  3. Correlation-breakdown stress (diversification failure where correlations -> 0.85)

Run from project root:
    python -m src.stress_test
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from datetime import date
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

from src.ingest import latest_macro, latest_prices
from src.risk_models import DEFAULT_WEIGHTS, compute_portfolio_returns

log = logging.getLogger("mrm.stress_test")

ROOT = Path(__file__).resolve().parents[1]
DB_PATH = ROOT / "data" / "mrm.duckdb"
SCHEMA_PATH = ROOT / "sql" / "schema.sql"


@dataclass(frozen=True)
class HistoricalScenario:
    name: str
    start: date
    end: date
    description: str


HISTORICAL_SCENARIOS = [
    HistoricalScenario(
        name="2011_US_Downgrade_Euro_Crisis",
        start=date(2011, 7, 22),
        end=date(2011, 10, 3),
        description="S&P US credit downgrade & European sovereign debt contagion",
    ),
    HistoricalScenario(
        name="2018_Volmageddon_Q4_Selloff",
        start=date(2018, 10, 1),
        end=date(2018, 12, 24),
        description="Fed tightening & late-2018 equity liquidity drawdown",
    ),
    HistoricalScenario(
        name="2020_COVID_Liquidity_Shock",
        start=date(2020, 2, 19),
        end=date(2020, 3, 23),
        description="Pandemic market freeze & cross-asset dash for cash",
    ),
    HistoricalScenario(
        name="2022_Inflation_Rate_Shock",
        start=date(2022, 1, 3),
        end=date(2022, 10, 12),
        description="Simultaneous equity and Treasury bond selloff (stock-bond correlation flip)",
    ),
]


@dataclass(frozen=True)
class SyntheticMacroShock:
    name: str
    shocks: dict[str, float]  # FRED series_id -> daily change shock (in native units)
    description: str


SYNTHETIC_SHOCKS = [
    SyntheticMacroShock(
        name="Equity_Vol_Spike",
        shocks={"VIXCLS": 15.0, "BAMLH0A0HYM2": 1.25, "DGS10": -0.25, "DCOILWTICO": -8.0},
        description="+15 pt VIX surge, +125 bps HY credit spread widening, flight-to-safety yield drop",
    ),
    SyntheticMacroShock(
        name="Stagflation_Rate_Shock",
        shocks={"VIXCLS": 8.0, "BAMLH0A0HYM2": 0.90, "DGS10": 0.40, "DCOILWTICO": 12.0},
        description="+40 bps 10Y yield spike, +$12 oil shock, widening credit spreads",
    ),
    SyntheticMacroShock(
        name="Credit_Liquidity_Freeze",
        shocks={"VIXCLS": 22.0, "BAMLH0A0HYM2": 2.50, "DGS10": -0.10, "DCOILWTICO": -12.0},
        description="Severe credit dislocation (+250 bps HY OAS) & VIX +22 pts",
    ),
]


def _connect() -> duckdb.DuckDBPyConnection:
    try:
        from src.db import get_connection  # type: ignore

        return get_connection()
    except Exception:
        con = duckdb.connect(str(DB_PATH))
        if SCHEMA_PATH.exists():
            con.execute(SCHEMA_PATH.read_text()).fetchall()
        return con


def run_historical_replay(
    port_returns: pd.Series,
    scenarios: list[HistoricalScenario] = HISTORICAL_SCENARIOS,
) -> pd.DataFrame:
    """Evaluate portfolio drawdown, worst day, and annualized vol across historical crises."""
    rows = []
    idx = pd.to_datetime(port_returns.index)
    for sc in scenarios:
        sub = port_returns.loc[(idx >= pd.Timestamp(sc.start)) & (idx <= pd.Timestamp(sc.end))]
        if sub.empty:
            continue
        cum_curve = np.exp(sub.cumsum())
        running_max = cum_curve.cummax()
        max_dd = float((cum_curve / running_max - 1.0).min())
        total_ret = float(cum_curve.iloc[-1] - 1.0)
        worst_day = float(sub.min())
        ann_vol = float(sub.std() * np.sqrt(252))

        rows.append({
            "scenario": sc.name,
            "start": sc.start,
            "end": sc.end,
            "trading_days": len(sub),
            "cumulative_return": round(total_ret, 4),
            "max_drawdown": round(max_dd, 4),
            "worst_1d_loss": round(worst_day, 4),
            "annualized_vol": round(ann_vol, 4),
        })
    return pd.DataFrame(rows)


def run_macro_factor_stress(
    asset_returns: pd.DataFrame,
    macro: pd.DataFrame,
    weights: dict[str, float] = DEFAULT_WEIGHTS,
    shocks: list[SyntheticMacroShock] = SYNTHETIC_SHOCKS,
) -> pd.DataFrame:
    """Estimate OLS factor betas to macro changes and apply synthetic stress shocks."""
    macro_diff = macro.diff().dropna()
    aligned = asset_returns.join(macro_diff, how="inner").dropna()
    if aligned.empty:
        raise RuntimeError("No overlapping dates between asset returns and macro series")

    tickers = [t for t in weights if t in asset_returns.columns]
    factor_cols = [c for c in macro_diff.columns]

    Y = aligned[tickers].to_numpy()
    X = np.column_stack([np.ones(len(aligned)), aligned[factor_cols].to_numpy()])
    betas, _, _, _ = np.linalg.lstsq(X, Y, rcond=None)  # shape: (1 + n_factors, n_tickers)
    factor_betas = betas[1:, :]

    w = np.array([weights[t] for t in tickers], dtype=float)
    w = w / w.sum()

    rows = []
    for shock in shocks:
        shock_vec = np.array([shock.shocks.get(col, 0.0) for col in factor_cols], dtype=float)
        asset_impacts = shock_vec @ factor_betas
        port_impact = float(asset_impacts @ w)
        worst_asset_idx = int(np.argmin(asset_impacts))

        rows.append({
            "scenario": shock.name,
            "stressed_1d_return": round(port_impact, 4),
            "worst_asset": tickers[worst_asset_idx],
            "worst_asset_impact": round(float(asset_impacts[worst_asset_idx]), 4),
            "description": shock.description,
        })
    return pd.DataFrame(rows)


def run_correlation_breakdown_stress(
    asset_returns: pd.DataFrame,
    weights: dict[str, float] = DEFAULT_WEIGHTS,
    stressed_corr: float = 0.85,
    confidence_level: float = 0.99,
) -> dict[str, float]:
    """Compare normal parametric VaR vs. stressed VaR when asset correlations spike to 0.85."""
    tickers = [t for t in weights if t in asset_returns.columns]
    recent = asset_returns[tickers].tail(250)
    w = np.array([weights[t] for t in tickers], dtype=float)
    w = w / w.sum()

    vols = recent.std().to_numpy()
    normal_cov = recent.cov().to_numpy()

    n = len(tickers)
    stress_corr_mat = np.full((n, n), stressed_corr)
    np.fill_diagonal(stress_corr_mat, 1.0)
    stressed_cov = np.outer(vols, vols) * stress_corr_mat

    z = float(abs(pd.Series(np.random.default_rng(42).standard_normal(200_000)).quantile(1.0 - confidence_level)))
    normal_var = -z * float(np.sqrt(w @ normal_cov @ w))
    stressed_var = -z * float(np.sqrt(w @ stressed_cov @ w))

    return {
        "normal_parametric_var_99": round(normal_var, 4),
        "stressed_corr_var_99": round(stressed_var, 4),
        "diversification_loss_pct": round((stressed_var / normal_var - 1.0) * 100.0, 2),
    }


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    con = _connect()
    try:
        prices = latest_prices(con)
        macro = latest_macro(con)
        port_ret, asset_ret = compute_portfolio_returns(prices)

        print("\n=== 1. HISTORICAL CRISIS REPLAY ===")
        print(run_historical_replay(port_ret).to_string(index=False))

        print("\n=== 2. SYNTHETIC MACRO-FACTOR SHOCKS ===")
        print(run_macro_factor_stress(asset_ret, macro).to_string(index=False))

        print("\n=== 3. CORRELATION BREAKDOWN (RHO -> 0.85) ===")
        for k, v in run_correlation_breakdown_stress(asset_ret).items():
            print(f"  {k}: {v}")
    finally:
        con.close()


if __name__ == "__main__":
    main()