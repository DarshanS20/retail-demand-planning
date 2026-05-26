DROP TABLE IF EXISTS llm_tool_calls;
DROP TABLE IF EXISTS llm_audit_log;
DROP TABLE IF EXISTS category_risk_summary;
DROP TABLE IF EXISTS store_risk_summary;
DROP TABLE IF EXISTS forecast_risk_scores;
DROP TABLE IF EXISTS calibration_summary;
DROP TABLE IF EXISTS cqr_corrections;
DROP TABLE IF EXISTS model_registry;
DROP TABLE IF EXISTS forecast_metrics;
DROP TABLE IF EXISTS actuals;
DROP TABLE IF EXISTS forecasts;
DROP TABLE IF EXISTS forecast_item_store;
DROP TABLE IF EXISTS forecast_runs;

CREATE TABLE forecast_runs (
    run_id TEXT PRIMARY KEY,
    forecast_origin_week INTEGER NOT NULL,
    horizon INTEGER NOT NULL DEFAULT 4,
    planning_window_label TEXT NOT NULL DEFAULT 'Weeks 274-277',
    model_family TEXT NOT NULL DEFAULT 'lightgbm_quantile',
    model_version TEXT NOT NULL,
    calibration_version TEXT,
    mlflow_parent_run_id TEXT,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    status TEXT NOT NULL DEFAULT 'loaded',
    notes TEXT
);

CREATE TABLE model_registry (
    model_id TEXT PRIMARY KEY,
    model_family TEXT NOT NULL,
    store_id TEXT NOT NULL,
    horizon INTEGER NOT NULL,
    quantile DOUBLE PRECISION NOT NULL,
    quantile_label TEXT NOT NULL,
    artifact_path TEXT NOT NULL,
    mlflow_run_id TEXT,
    mlflow_model_uri TEXT,
    model_stage TEXT NOT NULL DEFAULT 'artifact',
    training_start_week INTEGER,
    training_end_week INTEGER,
    registered_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE TABLE forecast_item_store (
    run_id TEXT NOT NULL REFERENCES forecast_runs(run_id),
    forecast_origin_week INTEGER NOT NULL,
    item_id TEXT NOT NULL,
    store_id TEXT NOT NULL,
    cat_id TEXT,
    dept_id TEXT,
    split TEXT,
    horizon INTEGER NOT NULL DEFAULT 4,
    sell_price_at_origin DOUBLE PRECISION,
    q50 DOUBLE PRECISION,
    lower_90_cqr_h4 DOUBLE PRECISION,
    upper_90_cqr_h4 DOUBLE PRECISION,
    lower_95_cqr_h4 DOUBLE PRECISION,
    upper_95_cqr_h4 DOUBLE PRECISION,
    q50_value_h4 DOUBLE PRECISION,
    upper_90_cqr_value_h4 DOUBLE PRECISION,
    upper_95_cqr_value_h4 DOUBLE PRECISION,
    calibrated_90_upside_unit_exposure_h4 DOUBLE PRECISION,
    calibrated_95_upside_unit_exposure_h4 DOUBLE PRECISION,
    calibrated_90_upside_value_exposure_h4 DOUBLE PRECISION,
    calibrated_95_upside_value_exposure_h4 DOUBLE PRECISION,
    demand_segment TEXT,
    zero_share_segment TEXT,
    review_needed BOOLEAN DEFAULT FALSE,
    review_reason TEXT,
    target_known BOOLEAN,
    actual_cumulative_demand DOUBLE PRECISION,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    PRIMARY KEY (run_id, forecast_origin_week, horizon, item_id, store_id)
);

CREATE TABLE forecasts (
    forecast_id TEXT PRIMARY KEY,
    run_id TEXT NOT NULL REFERENCES forecast_runs(run_id),
    forecast_origin_week INTEGER NOT NULL,
    store_id TEXT NOT NULL,
    item_id TEXT NOT NULL,
    dept_id TEXT,
    cat_id TEXT,
    horizon_weeks INTEGER NOT NULL,
    split TEXT,
    q50 DOUBLE PRECISION,
    q90 DOUBLE PRECISION,
    q95 DOUBLE PRECISION,
    lower_90_cqr DOUBLE PRECISION,
    upper_90_cqr DOUBLE PRECISION,
    lower_95_cqr DOUBLE PRECISION,
    upper_95_cqr DOUBLE PRECISION,
    cqr_qhat DOUBLE PRECISION,
    cqr95_qhat DOUBLE PRECISION,
    sell_price DOUBLE PRECISION,
    q50_value DOUBLE PRECISION,
    upper_90_cqr_value DOUBLE PRECISION,
    upper_95_cqr_value DOUBLE PRECISION,
    value_exposure DOUBLE PRECISION,
    calibrated_90_upside_value_exposure DOUBLE PRECISION,
    calibrated_95_upside_value_exposure DOUBLE PRECISION,
    demand_segment TEXT,
    zero_share_segment TEXT,
    review_needed BOOLEAN NOT NULL DEFAULT FALSE,
    review_reason TEXT,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE TABLE actuals (
    actual_id TEXT PRIMARY KEY,
    forecast_origin_week INTEGER NOT NULL,
    store_id TEXT NOT NULL,
    item_id TEXT NOT NULL,
    horizon_weeks INTEGER NOT NULL,
    split TEXT,
    actual_cumulative_demand DOUBLE PRECISION,
    sell_price DOUBLE PRECISION,
    actual_value DOUBLE PRECISION,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    UNIQUE (forecast_origin_week, store_id, item_id, horizon_weeks)
);

CREATE TABLE forecast_metrics (
    metric_id TEXT PRIMARY KEY,
    forecast_origin_week INTEGER NOT NULL,
    store_id TEXT NOT NULL,
    horizon_weeks INTEGER NOT NULL,
    split TEXT,
    segment_type TEXT NOT NULL,
    segment_value TEXT NOT NULL,
    pinball_q50 DOUBLE PRECISION,
    pinball_q90 DOUBLE PRECISION,
    pinball_q95 DOUBLE PRECISION,
    q90_coverage DOUBLE PRECISION,
    q95_coverage DOUBLE PRECISION,
    interval_90_cqr_coverage DOUBLE PRECISION,
    interval_95_cqr_coverage DOUBLE PRECISION,
    bias DOUBLE PRECISION,
    baseline_pinball_q90 DOUBLE PRECISION,
    evaluated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE TABLE cqr_corrections (
    run_id TEXT NOT NULL REFERENCES forecast_runs(run_id),
    store_id TEXT NOT NULL,
    interval_level DOUBLE PRECISION NOT NULL,
    lower_quantile DOUBLE PRECISION NOT NULL,
    upper_quantile DOUBLE PRECISION NOT NULL,
    qhat DOUBLE PRECISION NOT NULL,
    n_calibration_rows INTEGER NOT NULL,
    calibration_start_week INTEGER,
    calibration_end_week INTEGER,
    score_definition TEXT,
    non_shrinking BOOLEAN NOT NULL DEFAULT TRUE,
    PRIMARY KEY (run_id, store_id, interval_level)
);

CREATE TABLE calibration_summary (
    run_id TEXT NOT NULL REFERENCES forecast_runs(run_id),
    store_id TEXT NOT NULL,
    interval_level DOUBLE PRECISION NOT NULL,
    raw_coverage DOUBLE PRECISION,
    cqr_coverage DOUBLE PRECISION,
    qhat DOUBLE PRECISION,
    avg_raw_interval_width DOUBLE PRECISION,
    avg_cqr_interval_width DOUBLE PRECISION,
    n_rows INTEGER,
    PRIMARY KEY (run_id, store_id, interval_level)
);

CREATE TABLE forecast_risk_scores (
    run_id TEXT NOT NULL REFERENCES forecast_runs(run_id),
    forecast_origin_week INTEGER NOT NULL,
    horizon INTEGER NOT NULL,
    item_id TEXT NOT NULL,
    store_id TEXT NOT NULL,
    priority_score DOUBLE PRECISION NOT NULL,
    priority_rank_portfolio INTEGER,
    priority_rank_store INTEGER,
    priority_rank_category INTEGER,
    primary_reason TEXT,
    reason_codes TEXT[],
    calibration_risk_flag BOOLEAN DEFAULT FALSE,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    PRIMARY KEY (run_id, forecast_origin_week, horizon, item_id, store_id)
);

CREATE TABLE store_risk_summary (
    run_id TEXT NOT NULL REFERENCES forecast_runs(run_id),
    forecast_origin_week INTEGER NOT NULL,
    horizon INTEGER NOT NULL,
    store_id TEXT NOT NULL,
    n_item_store_rows INTEGER,
    sum_q50_value_h4 DOUBLE PRECISION,
    sum_upper_90_cqr_value_h4 DOUBLE PRECISION,
    sum_upper_95_cqr_value_h4 DOUBLE PRECISION,
    sum_calibrated_90_upside_value_exposure_h4 DOUBLE PRECISION,
    sum_calibrated_95_upside_value_exposure_h4 DOUBLE PRECISION,
    n_review_flagged_rows INTEGER,
    top_category_by_exposure TEXT,
    PRIMARY KEY (run_id, forecast_origin_week, horizon, store_id)
);

CREATE TABLE category_risk_summary (
    run_id TEXT NOT NULL REFERENCES forecast_runs(run_id),
    forecast_origin_week INTEGER NOT NULL,
    horizon INTEGER NOT NULL,
    store_id TEXT,
    cat_id TEXT NOT NULL,
    dept_id TEXT,
    n_item_store_rows INTEGER,
    sum_q50_value_h4 DOUBLE PRECISION,
    sum_calibrated_90_upside_value_exposure_h4 DOUBLE PRECISION,
    sum_calibrated_95_upside_value_exposure_h4 DOUBLE PRECISION,
    n_review_flagged_rows INTEGER
);

CREATE TABLE llm_audit_log (
    event_id UUID PRIMARY KEY,
    session_id UUID NOT NULL,
    run_id TEXT,
    page TEXT NOT NULL,
    scope_json JSONB NOT NULL,
    question TEXT NOT NULL,
    answer TEXT,
    tools_used TEXT[],
    guardrail_status TEXT,
    guardrail_notes TEXT,
    langsmith_trace_url TEXT,
    model_name TEXT,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE TABLE llm_tool_calls (
    tool_call_id UUID PRIMARY KEY,
    session_id UUID NOT NULL,
    tool_name TEXT NOT NULL,
    tool_args JSONB,
    scope_json JSONB,
    result_summary JSONB,
    langsmith_trace_url TEXT,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX idx_forecast_item_store_filters ON forecast_item_store (forecast_origin_week, horizon, store_id, cat_id);
CREATE INDEX idx_forecasts_filters ON forecasts (forecast_origin_week, store_id, horizon_weeks, cat_id);
CREATE INDEX idx_actuals_join ON actuals (forecast_origin_week, store_id, item_id, horizon_weeks);
CREATE INDEX idx_metrics_filters ON forecast_metrics (forecast_origin_week, store_id, horizon_weeks, segment_type);
CREATE INDEX idx_risk_queue ON forecast_risk_scores (run_id, forecast_origin_week, horizon, priority_score DESC);
