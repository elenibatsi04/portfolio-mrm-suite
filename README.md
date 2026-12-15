# portfolio-mrm-suite
# Automated Model Risk Management (MRM) & Stress-Testing Suite

[![MRM Governance & Test Suite](https://github.com/elenibatsi04/portfolio-mrm-suite/actions/workflows/ci.yml/badge.svg)](https://github.com/elenibatsi04/portfolio-mrm-suite/actions/workflows/ci.yml)
![Python 3.12](https://img.shields.io/badge/python-3.12-blue.svg)
![DuckDB](https://img.shields.io/badge/database-DuckDB-yellow.svg)

An end-to-end quantitative risk engineering and regulatory model validation pipeline built around banking model governance standards (**Basel III/IV** and **SR 11-7**). The suite ingests point-in-time market and macroeconomic data, runs competing Value-at-Risk (VaR) and Expected Shortfall (ES) models, executes formal statistical backtests, and enforces automated governance gates via CI/CD.

---

## Executive Summary

* **Why Static Risk Models Fail Under Stress:** Rolling 250-day Historical Simulation VaR reacts too slowly to sudden volatility regime shifts, causing back-to-back breach clustering during liquidity shocks (e.g., March 2020) and failing the **Christoffersen Markov Independence Test** ($p < 0.05$).
* **Dynamic Volatility Resolution:** Modeling conditional heteroskedasticity via **GARCH(1,1) with Student-$t$ innovations** and **Filtered Historical Simulation (FHS)** dynamically widens risk bands during market turbulence, eliminating breach clustering while maintaining **Basel Green/Yellow** compliance.
* **Point-in-Time Auditability:** Every ingested price and macro record is stored in an append-only **DuckDB** schema keyed on `ingestion_timestamp`, preventing look-ahead bias from retroactive dividend adjustments or macro revisions.
* **Automated CI/CD Model Governance:** A `pytest` compliance suite integrated into **GitHub Actions** blocks code changes if Expected Shortfall violates sub-additivity coherence ($\text{ES} > \text{VaR}$) or if production risk engines enter the **Basel Red Zone**.

---

## System Architecture

┌───────────────────────────┐      ┌─────────────────────────────────────┐
│   External Data Feeds     │      │     DuckDB Point-in-Time Store      │
│ • Yahoo Finance (OHLCV)   │─────▶│ • prices (append-only versioned)    │
│ • FRED Macro CSVs (VIX,   │      │ • macro_indicators                  │
│   Treasury Yields, OAS)   │      │ • var_forecasts & audit_logs        │
└───────────────────────────┘      └──────────────────┬──────────────────┘
                                                      │
                    ┌─────────────────────────────────┼─────────────────────────────────┐
                    ▼                                 ▼                                 ▼
     ┌─────────────────────────────┐   ┌─────────────────────────────┐   ┌─────────────────────────────┐
     │     Risk Engines            │   │   Regulatory Backtesting    │   │    Stress-Testing Lab       │
     │ • Historical VaR (250d)     │   │ • Basel Traffic Light       │   │ • Historical Crisis Replay  │
     │ • Parametric GARCH(1,1)-t   │──▶│ • Kupiec POF Coverage Test  │   │ • OLS Macro-Factor Shocks   │
     │ • Filtered Hist. Sim (FHS)  │   │ • Christoffersen Ind. Test  │   │ • Correlation Spike (ρ→0.85)│
     └─────────────────────────────┘   └──────────────┬──────────────┘   └─────────────────────────────┘
                                                      │
                                                      ▼
                                       ┌─────────────────────────────┐
                                       │  Governance & Audit Layer   │
                                       │ • pytest Compliance Gates   │
                                       │ • GitHub Actions CI         │
                                       │ • Streamlit Audit Dashboard │
                                       └─────────────────────────────┘

