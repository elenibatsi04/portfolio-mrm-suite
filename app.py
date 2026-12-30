"""Streamlit audit dashboard for portfolio-mrm-suite.

Read-only view over the DuckDB file: VaR model performance, Basel traffic-light
status, backtest audit trail and data lineage.

    streamlit run app.py
"""

from __future__ import annotations

from datetime import date, timedelta
from pathlib import Path

import duckdb
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

DEFAULT_DB = Path(__file__).resolve().parent / "data" / "mrm.duckdb"
ZONE_COLORS = {"GREEN": "#2e7d32", "YELLOW": "#f9a825", "RED": "#c62828"}

st.set_page_config(page_title="MRM Audit Dashboard", layout="wide")


# --------------------------------------------------------------------------- #
# Data access
# --------------------------------------------------------------------------- #
@st.cache_resource
def get_con(db_path: str) -> duckdb.DuckDBPyConnection:
    return duckdb.connect(db_path, read_only=True)


@st.cache_data(ttl=60, show_spinner=False)
def query(db_path: str, sql: str, params: tuple = ()) -> pd.DataFrame:
    return get_con(db_path).execute(sql, list(params)).df()


def table_has_rows(db_path: str, table: str) -> bool:
    try:
        return query(db_path, f"SELECT count(*) AS n FROM {table}")["n"].iloc[0] > 0
    except duckdb.Error:
        return False


# --------------------------------------------------------------------------- #
# Sidebar
# --------------------------------------------------------------------------- #
st.sidebar.title("MRM Audit")
db_path = st.sidebar.text_input("DuckDB file", str(DEFAULT_DB))

if not Path(db_path).exists():
    st.error(f"Database not found at {db_path}. Run `python -m src.ingest` first.")
    st.stop()

if st.sidebar.button("Refresh data"):
    query.clear()

has_var = table_has_rows(db_path, "var_forecasts")
has_audit = table_has_rows(db_path, "audit_logs")

st.title("Model Risk Management: VaR Audit")

tab_overview, tab_perf, tab_audit, tab_data = st.tabs(
    ["Governance overview", "Model performance", "Audit trail", "Data lineage"]
)

# --------------------------------------------------------------------------- #
# Governance overview
# --------------------------------------------------------------------------- #
with tab_overview:
    if not has_audit:
        st.info("No backtest results yet. Run the backtest step to populate audit_logs.")
    else:
        latest = query(db_path, """
            SELECT * FROM audit_logs
            QUALIFY row_number() OVER (PARTITION BY model_name ORDER BY run_timestamp DESC) = 1
            ORDER BY model_name
        """)
        n_pass = int(latest["passed_governance"].sum())
        c1, c2, c3 = st.columns(3)
        c1.metric("Models audited", len(latest))
        c2.metric("Passing governance", f"{n_pass} of {len(latest)}")
        c3.metric("Latest run", str(latest["run_timestamp"].max())[:19])

        for _, r in latest.iterrows():
            with st.container(border=True):
                a, b, c, d, e = st.columns([2, 1, 1, 1, 1])
                a.subheader(r["model_name"])
                a.caption(f"{r['window_start']} to {r['window_end']}, {r['total_observations']} observations")
                b.metric("Breaches", int(r["breach_count"]))
                zone = r["basel_zone"]
                c.markdown(
                    f"**Basel zone**<br><span style='color:{ZONE_COLORS.get(zone, '#555')};"
                    f"font-weight:700;font-size:1.4rem'>{zone}</span>",
                    unsafe_allow_html=True,
                )
                d.metric("Kupiec p", f"{r['kupiec_pof_pvalue']:.3f}")
                e.metric("Christoffersen p", f"{r['christoffersen_ind_pvalue']:.3f}")
                if r["passed_governance"]:
                    st.success("Passed governance")
                else:
                    st.error("Failed governance")
                if r["notes"]:
                    st.caption(r["notes"])

# --------------------------------------------------------------------------- #
# Model performance
# --------------------------------------------------------------------------- #
with tab_perf:
    if not has_var:
        st.info("No forecasts yet. Run the risk model step to populate var_forecasts.")
    else:
        models = query(db_path, "SELECT DISTINCT model_name FROM var_forecasts ORDER BY 1")["model_name"].tolist()
        levels = query(db_path, "SELECT DISTINCT confidence_level FROM var_forecasts ORDER BY 1")["confidence_level"].tolist()
        bounds = query(db_path, "SELECT min(forecast_date) AS lo, max(forecast_date) AS hi FROM var_forecasts").iloc[0]

        f1, f2, f3 = st.columns([2, 1, 2])
        model = f1.selectbox("Model", models)
        level = f2.selectbox("Confidence", levels, index=len(levels) - 1, format_func=lambda x: f"{x:.1%}")
        lo, hi = pd.to_datetime(bounds["lo"]).date(), pd.to_datetime(bounds["hi"]).date()
        window = f3.date_input("Window", (max(lo, hi - timedelta(days=730)), hi), min_value=lo, max_value=hi)
        if isinstance(window, date) or len(window) != 2:
            st.info("Pick an end date to finish the range. Showing the full range for now.")
            window = (lo, hi)

        df = query(db_path, """
            SELECT forecast_date, var_estimate, es_estimate, realized_return, is_breach, run_timestamp
            FROM var_forecasts
            WHERE model_name = ? AND confidence_level = ? AND forecast_date BETWEEN ? AND ?
            QUALIFY row_number() OVER (PARTITION BY forecast_date ORDER BY run_timestamp DESC) = 1
            ORDER BY forecast_date
        """, (model, level, window[0], window[1]))

        if df.empty:
            st.warning("No forecasts for this selection.")
        else:
            df["forecast_date"] = pd.to_datetime(df["forecast_date"])
            breaches = df[df["is_breach"] == True]  # noqa: E712
            expected = (1 - level) * df["realized_return"].notna().sum()

            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Observations", int(df["realized_return"].notna().sum()))
            m2.metric("Breaches", len(breaches))
            m3.metric("Expected breaches", f"{expected:.1f}")
            m4.metric("Average VaR", f"{df['var_estimate'].mean():.2%}")

            fig = go.Figure()
            fig.add_trace(go.Scatter(x=df["forecast_date"], y=df["realized_return"], name="Realized return",
                                     line=dict(color="#607d8b", width=1)))
            fig.add_trace(go.Scatter(x=df["forecast_date"], y=df["var_estimate"], name="VaR",
                                     line=dict(color="#1565c0", width=2)))
            fig.add_trace(go.Scatter(x=df["forecast_date"], y=df["es_estimate"], name="Expected shortfall",
                                     line=dict(color="#6a1b9a", width=1, dash="dot")))
            fig.add_trace(go.Scatter(x=breaches["forecast_date"], y=breaches["realized_return"], mode="markers",
                                     name="Breach", marker=dict(color="#c62828", size=8, symbol="x")))
            fig.update_layout(height=450, yaxis_tickformat=".1%", margin=dict(t=30, b=10),
                              legend=dict(orientation="h", y=1.08))
            st.plotly_chart(fig, width="stretch")

            st.markdown("**Rolling 250-day breach count**")
            roll = df.set_index("forecast_date")["is_breach"].fillna(False).astype(int).rolling(250, min_periods=60).sum()
            rfig = go.Figure(go.Scatter(x=roll.index, y=roll.values, name="Breaches", line=dict(color="#1565c0")))
            if abs(level - 0.99) < 1e-9:  # Basel zones are defined for 99% VaR over 250 days
                rfig.add_hrect(y0=0, y1=4.5, fillcolor=ZONE_COLORS["GREEN"], opacity=0.10, line_width=0)
                rfig.add_hrect(y0=4.5, y1=9.5, fillcolor=ZONE_COLORS["YELLOW"], opacity=0.12, line_width=0)
                rfig.add_hrect(y0=9.5, y1=max(12, roll.max() + 2), fillcolor=ZONE_COLORS["RED"], opacity=0.10, line_width=0)
            rfig.update_layout(height=300, margin=dict(t=10, b=10), yaxis_title="Breaches in window")
            st.plotly_chart(rfig, width="stretch")
            if abs(level - 0.99) > 1e-9:
                st.caption("Basel traffic-light bands apply to 99% VaR and are only drawn at that level.")

            with st.expander("Breach dates"):
                st.dataframe(breaches[["forecast_date", "realized_return", "var_estimate", "es_estimate"]],
                             width="stretch", hide_index=True)

# --------------------------------------------------------------------------- #
# Audit trail
# --------------------------------------------------------------------------- #
with tab_audit:
    if not has_audit:
        st.info("audit_logs is empty.")
    else:
        audit = query(db_path, "SELECT * FROM audit_logs ORDER BY run_timestamp DESC")
        pick = st.multiselect("Models", sorted(audit["model_name"].unique()))
        only_fail = st.checkbox("Failed governance only")
        view = audit
        if pick:
            view = view[view["model_name"].isin(pick)]
        if only_fail:
            view = view[~view["passed_governance"]]
        st.dataframe(view, width="stretch", hide_index=True)
        st.download_button("Download CSV", view.to_csv(index=False).encode(), "audit_logs.csv", "text/csv")

# --------------------------------------------------------------------------- #
# Data lineage
# --------------------------------------------------------------------------- #
with tab_data:
    if not table_has_rows(db_path, "prices"):
        st.info("No market data yet. Run `python -m src.ingest`.")
    else:
        px = query(db_path, """
            SELECT ticker,
                   count(DISTINCT market_date) AS days,
                   min(market_date) AS first_date,
                   max(market_date) AS last_date,
                   count(*) - count(DISTINCT market_date) AS revisions,
                   max(ingestion_timestamp) AS last_ingested
            FROM prices GROUP BY ticker ORDER BY ticker
        """)
        newest = pd.to_datetime(px["last_date"]).max().date()
        if (date.today() - newest).days > 5:
            st.warning(f"Latest market date is {newest}, more than 5 days old.")
        st.markdown("**Prices**")
        st.dataframe(px, width="stretch", hide_index=True)

        if table_has_rows(db_path, "macro_indicators"):
            mac = query(db_path, """
                SELECT series_id,
                       count(DISTINCT observation_date) AS observations,
                       min(observation_date) AS first_date,
                       max(observation_date) AS last_date,
                       count(*) - count(DISTINCT observation_date) AS revisions,
                       max(ingestion_timestamp) AS last_ingested
                FROM macro_indicators GROUP BY series_id ORDER BY series_id
            """)
            st.markdown("**Macro indicators**")
            st.dataframe(mac, width="stretch", hide_index=True)
        st.caption("Revisions are rows stored beyond the first version of a date, kept for point-in-time reproducibility.")