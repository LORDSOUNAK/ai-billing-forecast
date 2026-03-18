CREATE SCHEMA IF NOT EXISTS PREDICTIONS;

-- Customer Churn Probability predictions
CREATE TABLE IF NOT EXISTS PREDICTIONS.CUSTOMER_CHURN_PROB (
    customer_id VARCHAR(255) NOT NULL,
    forecast_run_date DATE NOT NULL,
    churn_prob FLOAT NOT NULL,
    shap_feature_1 VARCHAR(255),
    shap_value_1 FLOAT,
    shap_feature_2 VARCHAR(255),
    shap_value_2 FLOAT,
    shap_feature_3 VARCHAR(255),
    shap_value_3 FLOAT,
    shap_feature_4 VARCHAR(255),
    shap_value_4 FLOAT,
    shap_feature_5 VARCHAR(255),
    shap_value_5 FLOAT,
    PRIMARY KEY (customer_id, forecast_run_date)
);

-- Customer Billing Block Probability predictions
CREATE TABLE IF NOT EXISTS PREDICTIONS.CUSTOMER_BLOCK_PROB (
    customer_id VARCHAR(255) NOT NULL,
    forecast_run_date DATE NOT NULL,
    block_prob FLOAT NOT NULL,
    shap_feature_1 VARCHAR(255),
    shap_value_1 FLOAT,
    shap_feature_2 VARCHAR(255),
    shap_value_2 FLOAT,
    shap_feature_3 VARCHAR(255),
    shap_value_3 FLOAT,
    shap_feature_4 VARCHAR(255),
    shap_value_4 FLOAT,
    shap_feature_5 VARCHAR(255),
    shap_value_5 FLOAT,
    PRIMARY KEY (customer_id, forecast_run_date)
);

-- Time-series Revenue Forecast predictions (DeepAR output)
CREATE TABLE IF NOT EXISTS PREDICTIONS.REVENUE_FORECAST (
    customer_id VARCHAR(255) NOT NULL,
    forecast_run_date DATE NOT NULL,
    billing_month DATE NOT NULL,
    revenue_p10 FLOAT NOT NULL,
    revenue_p50 FLOAT NOT NULL,
    revenue_p90 FLOAT NOT NULL,
    PRIMARY KEY (customer_id, forecast_run_date, billing_month)
);

-- Model accuracy tracking
CREATE TABLE IF NOT EXISTS PREDICTIONS.FORECAST_ACCURACY (
    forecast_run_date DATE NOT NULL,
    model_name VARCHAR(100) NOT NULL,
    metric_name VARCHAR(100) NOT NULL,
    metric_value FLOAT NOT NULL,
    PRIMARY KEY (forecast_run_date, model_name, metric_name)
);

-- Materialized view for Dashboarding (Roll-Up Aggregation)
-- Joins with a hypothetical dim_customer table to get segment, region, product_line
CREATE OR REPLACE MATERIALIZED VIEW PREDICTIONS.AGGREGATE_FORECAST AS
SELECT
    c.region,
    c.segment,
    c.product_line,
    rf.billing_month,
    rf.forecast_run_date,
    COUNT(DISTINCT rf.customer_id) AS total_customers,
    SUM(CASE WHEN cp.churn_prob > 0.5 THEN 1 ELSE 0 END) AS predicted_churns,
    SUM(CASE WHEN bp.block_prob > 0.5 THEN 1 ELSE 0 END) AS predicted_blocks,
    SUM(rf.revenue_p10) AS revenue_p10,
    SUM(rf.revenue_p50) AS revenue_p50,
    SUM(rf.revenue_p90) AS revenue_p90,
    -- Simple attribution for at-risk revenue:
    SUM(CASE WHEN cp.churn_prob > 0.5 THEN rf.revenue_p50 ELSE 0 END) AS revenue_not_generated_churn,
    SUM(CASE WHEN bp.block_prob > 0.5 THEN rf.revenue_p50 ELSE 0 END) AS revenue_not_generated_block
FROM PREDICTIONS.REVENUE_FORECAST rf
LEFT JOIN PREDICTIONS.CUSTOMER_CHURN_PROB cp 
    ON rf.customer_id = cp.customer_id AND rf.forecast_run_date = cp.forecast_run_date
LEFT JOIN PREDICTIONS.CUSTOMER_BLOCK_PROB bp 
    ON rf.customer_id = bp.customer_id AND rf.forecast_run_date = bp.forecast_run_date
-- Assuming a DIM_CUSTOMER table exists in the ANALYTICS schema
LEFT JOIN ANALYTICS.DIM_CUSTOMER c 
    ON rf.customer_id = c.customer_id
GROUP BY 
    c.region,
    c.segment,
    c.product_line,
    rf.billing_month,
    rf.forecast_run_date;
