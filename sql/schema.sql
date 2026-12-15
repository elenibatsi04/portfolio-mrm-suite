-- 1. Daily Asset Prices (Point-in-time versioned)
CREATE TABLE IF NOT EXISTS prices (
    ticker VARCHAR NOT NULL,
    market_date DATE NOT NULL,
    open DOUBLE,
    high DOUBLE,
    low DOUBLE,
    close DOUBLE,
    adj_close DOUBLE NOT NULL,
    volume BIGINT,
    ingestion_timestamp TIMESTAMP NOT NULL,
    PRIMARY KEY (ticker, market_date, ingestion_timestamp)
);

-- 2. Macroeconomic & Stress Indicators (e.g., VIX, Credit Spreads from FRED)
CREATE TABLE IF NOT EXISTS macro_indicators (
    series_id VARCHAR NOT NULL,
    observation_date DATE NOT NULL,
    value DOUBLE NOT NULL,
    ingestion_timestamp TIMESTAMP NOT NULL,
    PRIMARY KEY (series_id, observation_date, ingestion_timestamp)
);

-- 3. Daily Risk Model Forecasts & Realized P&L
CREATE TABLE IF NOT EXISTS var_forecasts (
    forecast_date DATE NOT NULL,
    model_name VARCHAR NOT NULL,          -- e.g., 'historical_250d', 'garch_1_1', 'fhs'
    confidence_level DOUBLE NOT NULL,     -- e.g., 0.99
    var_estimate DOUBLE NOT NULL,         -- Predicted max loss (negative return or dollar loss)
    es_estimate DOUBLE NOT NULL,          -- Expected Shortfall (CVaR)
    realized_return DOUBLE,               -- Actual portfolio return on forecast_date
    is_breach BOOLEAN,                    -- TRUE if realized_return < var_estimate
    run_timestamp TIMESTAMP NOT NULL,
    PRIMARY KEY (forecast_date, model_name, confidence_level, run_timestamp)
);

-- 4. Regulatory Backtest & Governance Audit Logs
CREATE TABLE IF NOT EXISTS audit_logs (
    audit_id VARCHAR PRIMARY KEY,
    run_timestamp TIMESTAMP NOT NULL,
    model_name VARCHAR NOT NULL,
    window_start DATE NOT NULL,
    window_end DATE NOT NULL,
    total_observations INTEGER NOT NULL,
    breach_count INTEGER NOT NULL,
    basel_zone VARCHAR NOT NULL,          -- 'GREEN', 'YELLOW', or 'RED'
    kupiec_pof_pvalue DOUBLE NOT NULL,
    christoffersen_ind_pvalue DOUBLE NOT NULL,
    passed_governance BOOLEAN NOT NULL,
    notes VARCHAR
);