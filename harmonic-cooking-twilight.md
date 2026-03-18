# AI-Based Billing Forecasting System — Architecture Plan

## Context

The customer maintains billing data in SAP, which flows through AWS (medallion architecture) to Snowflake (cleaning) and into PowerBI/Tableau reports. Monthly billing variations due to cancellations, credit blocks, and other factors make revenue unpredictable. This architecture introduces an ML forecasting layer on AWS SageMaker with a GenAI natural-language what-if interface, producing customer-level predictions that roll up to segment/region/product-line views.

---

## 1. End-to-End Data Architecture

```
SAP (ECC/S4HANA) ─── Billing Docs (VBRK/VBRP), Customers (KNA1), Accounting (BSID/BSAD)
       │
       ▼
AWS Landing Zone (S3)
       │  AWS Glue / Lambda extractors
       ▼
┌──────────────────── Medallion Architecture ────────────────────┐
│  S3 Bronze ──► S3 Silver (dedup, conform) ──► S3 Gold (biz-ready) │
└────────────────────────────────────────────────────────────────┘
       │
       ▼
Snowflake
  ├─ RAW schema (Bronze mirror)
  ├─ CURATED schema (Silver)
  └─ ANALYTICS schema (Gold) ◄── source for ML features
       │
       ▼
SageMaker Feature Store (online + offline)
       │
       ▼
SageMaker Training → Batch Inference
       │
       ▼
Predictions → S3 (Parquet) → Snowpipe → Snowflake PREDICTIONS schema
       │
       ├──► PowerBI / Tableau (forecast dashboards)
       └──► GenAI What-If Query Layer (Bedrock + Lambda + API Gateway)
```

**Key integration patterns:**
- **Snowflake → Feature Store**: Scheduled AWS Glue job queries Snowflake ANALYTICS via Spark connector, computes features, writes to SageMaker Feature Store (nightly/post-billing-close)
- **Predictions → Snowflake**: SageMaker Batch Transform writes Parquet to S3; Snowpipe auto-ingests into `PREDICTIONS` schema
- **Snowflake stays the single consumption layer** for both BI tools and GenAI queries

---

## 2. Feature Engineering

### Customer Behavioral Features
| Feature | Source | Description |
|---|---|---|
| `billing_frequency_3m/6m/12m` | VBRK | Billing doc count per period |
| `avg_billing_amount_3m/6m/12m` | VBRP | Moving average of billed amounts |
| `billing_amount_trend` | VBRP | Slope of monthly billing (growth/decline) |
| `days_since_last_billing` | VBRK | Recency signal |
| `payment_delay_avg_days` | BSID/BSAD | Avg days invoice-to-payment |
| `payment_delay_trend` | BSID/BSAD | Is customer paying slower over time |
| `credit_memo_count_6m` | VBRK | Returns/adjustments — cancellation signal |
| `dunning_level_max` | MHNK | Highest dunning level — block predictor |
| `open_items_count` | BSID | Unpaid invoices |
| `overdue_amount_ratio` | BSID | Overdue / total outstanding |

### Customer Structural Features
- `customer_segment`, `customer_region`, `product_line_mix`, `contract_tenure_months`, `contract_type`, `number_of_active_contracts`

### Temporal Features
- `month_of_year` (sin/cos encoded), `quarter_end_flag`, `fiscal_year_period`, `days_in_month`

### Feature Store Organization
- **Entity**: `customer_id` | **Event time**: `billing_period_date` (monthly grain)
- **Feature groups**: `customer_billing_behavior`, `customer_payment_behavior`, `customer_profile`, `calendar_features`

---

## 3. ML Models

### Model A — Customer Churn/Cancellation Probability

| Aspect | Detail |
|---|---|
| **Algorithm** | **XGBoost** (binary classifier) via SageMaker built-in container |
| **Why XGBoost** | Best-in-class for tabular data, interpretable, fast, handles imbalanced classes natively |
| **Target** | `cancelled_next_month` (binary) |
| **Key hyperparams** | `max_depth`: 4-8, `eta`: 0.01-0.3, `scale_pos_weight`: neg/pos ratio, `num_round`: 200-1000 with early stopping |
| **Evaluation** | PR-AUC (primary), F1 at business threshold, calibration curve |
| **Output** | Per-customer churn probability + SHAP top-5 feature explanations |

### Model B — Customer Billing Block Probability

| Aspect | Detail |
|---|---|
| **Algorithm** | **XGBoost** (binary classifier) — same framework, different target |
| **Target** | `blocked_next_month` (binary — credit-blocked) |
| **Feature emphasis** | Payment delays, dunning level, overdue ratio, credit limit utilization (`obligo/credit_limit` from S066) |
| **Output** | Per-customer block probability + SHAP explanations |

### Model C — Revenue Time-Series Forecasting

| Aspect | Detail |
|---|---|
| **Algorithm** | **Amazon DeepAR** (probabilistic forecasting) |
| **Why DeepAR** | Handles thousands of related time series, learns cross-customer patterns, produces probabilistic output (P10/P50/P90) |
| **Why NOT Prophet** | Doesn't scale to customer-level, no cross-series learning |
| **Input** | Each customer's monthly billing as a time series, with `cat` features (segment, region, product line) and `dynamic_feat` = **churn_prob + block_prob from Models A & B** |
| **Key hyperparams** | `prediction_length`: 12, `context_length`: 24+, `likelihood`: negative-binomial, `num_cells`: 40-80, `num_layers`: 2-3 |
| **Output** | Per-customer, per-month P10/P50/P90 revenue quantiles |

### Multi-Horizon Strategy (Single Model)

Train one DeepAR model with `prediction_length=12`, then slice:
- **Next month**: Month 1 prediction (highest confidence, operational decisions)
- **Quarterly (1-3 months)**: Sum months 1-3 (quarterly planning)
- **Annual (6-12 months)**: Sum months 1-12 (budget planning, wider confidence intervals)

Churn/block probabilities are forward-filled as dynamic features for months 2-12.

### Roll-Up Aggregation (in Snowflake SQL)

Customer-level forecasts summed by region/segment/product-line. For accurate aggregate confidence intervals on annual horizon, a post-processing Lambda runs Monte Carlo simulation (1000 draws/customer, sum, take quantiles).

---

## 4. Technology Stack

| Layer | Technology |
|---|---|
| Feature Engineering | AWS Glue 4.0 (PySpark) |
| Feature Store | SageMaker Feature Store (online + offline) |
| Model Training | SageMaker Training Jobs — built-in XGBoost 1.7, DeepAR |
| Hyperparameter Tuning | SageMaker Automatic Model Tuning (Bayesian) |
| Model Registry | SageMaker Model Registry (approval workflow) |
| Batch Inference | SageMaker Batch Transform |
| Explainability | SHAP via SageMaker Clarify |
| Orchestration | SageMaker Pipelines |
| Experiment Tracking | SageMaker Experiments |
| Monitoring | SageMaker Model Monitor (data quality + model quality + drift) |
| GenAI / LLM | Amazon Bedrock (Claude) |
| API Layer | AWS Lambda + API Gateway |
| Infrastructure-as-Code | AWS CDK (Python) |
| Scheduling | Amazon EventBridge (monthly trigger) |

---

## 5. MLOps Pipeline (SageMaker Pipelines)

```
[EventBridge: monthly trigger, ~3rd business day after billing close]
    │
    ▼
Step 1: Feature Engineering (Glue PySpark)
    │   Read Snowflake ANALYTICS → compute features → write to Feature Store
    │
    ├──► Step 2a: Train Churn Model (XGBoost)     ┐
    ├──► Step 2b: Train Block Model (XGBoost)      ┘ parallel
    │
    ▼
Step 3: Evaluate Churn + Block (compare PR-AUC vs baseline, SHAP explanations)
    │
    ▼
Step 4: Register Models (auto-approve if within tolerance, else manual)
    │
    ▼
Step 5: Batch Inference — Churn + Block (score all active customers)
    │
    ▼
Step 6: Train Revenue Model (DeepAR, uses churn/block probs as features)
    │
    ▼
Step 7: Evaluate Revenue Model (weighted quantile loss, MAPE)
    │
    ▼
Step 8: Batch Inference — Revenue (12-month forecast per customer)
    │
    ▼
Step 9: Write to S3 → Snowpipe → Snowflake PREDICTIONS schema
    │
    ▼
Step 10: Model Monitor baseline update + data quality check
```

**Retraining**: Monthly (aligned with billing cycle). Spot instances enabled (`use_spot_instances=True`).

**Drift detection**: SageMaker Model Monitor — daily data quality checks, monthly model quality checks against actuals, feature attribution drift via Clarify NDCG.

**Rollback**: Model Registry stores all versions with lineage; Batch Transform can point to any prior approved version.

---

## 6. GenAI What-If Analysis Layer

```
User (Web UI or embedded in PowerBI)
    │
    ▼
API Gateway (REST) → Lambda "Query Orchestrator"
    │
    ├──► Bedrock (Claude 3.5 Sonnet): NL → intent + SQL generation
    ├──► Snowflake: execute generated SQL on PREDICTIONS schema (read-only role)
    └──► Bedrock (Claude): narrate results in business language
    │
    ▼
Response: narrative answer + data table + chart spec
```

**Example**: "What if EMEA cancellation rate increases by 5%?"
→ Claude generates SQL that adjusts stored churn probabilities, recalculates revenue impact, executes against Snowflake, returns narrative like: *"Projected Q2 EMEA revenue impact: -$2.3M (from $45.1M to $42.8M). Top 3 at-risk segments: ..."*

**Guardrails**: Bedrock Guardrails (SQL injection prevention, read-only scope, PII blocking). Common queries cached in DynamoDB (24h TTL). Latency target: <8 seconds.

**PowerBI embedding**: Lightweight React chat widget in PowerBI's embedded web content visual — no backend changes needed.

---

## 7. Snowflake PREDICTIONS Schema

```sql
PREDICTIONS.CUSTOMER_CHURN_PROB
  (customer_id, forecast_run_date, churn_prob, shap_feature_1..5, shap_value_1..5)

PREDICTIONS.CUSTOMER_BLOCK_PROB
  (customer_id, forecast_run_date, block_prob, shap_feature_1..5, shap_value_1..5)

PREDICTIONS.REVENUE_FORECAST
  (customer_id, forecast_run_date, billing_month, revenue_p10, revenue_p50, revenue_p90)

PREDICTIONS.FORECAST_ACCURACY
  (forecast_run_date, model_name, metric_name, metric_value)

PREDICTIONS.AGGREGATE_FORECAST  -- materialized view
  (region, segment, product_line, billing_month, forecast_run_date,
   total_customers, predicted_churns, predicted_blocks,
   revenue_p10, revenue_p50, revenue_p90,
   revenue_not_generated_churn, revenue_not_generated_block)
```

### Dashboard Design (PowerBI/Tableau)
1. **Executive Summary** — Aggregate revenue forecast fan chart (P10/P50/P90) vs actuals
2. **Revenue at Risk** — `revenue_not_generated` by churn + block, broken by region/segment/product
3. **Customer Risk Drill-Down** — Ranked customer list with SHAP explanation bar charts
4. **Forecast Accuracy Tracker** — Historical MAPE and PR-AUC trends
5. **What-If Scenario Panel** — Embedded GenAI chat widget

---

## 8. Cost Estimate (500K active customers, monthly pipeline)

| Component | Instance | Monthly Cost |
|---|---|---|
| Feature Engineering (Glue) | 10 DPUs, ~30 min | ~$7 |
| XGBoost Training (x2) | ml.m5.4xlarge, ~10 min each | ~$2 |
| DeepAR Training | ml.p3.2xlarge, ~2 hours | ~$8 |
| Batch Transform | ml.m5.4xl + ml.p3.2xl | ~$5 |
| Model Monitor | ml.m5.large, daily | ~$5 |
| Feature Store (S3) | ~10 GB | ~$0.25 |
| Bedrock (Claude) | ~5K queries/month | ~$50-150 |
| Lambda + API Gateway | On-demand | ~$5 |
| **Total incremental ML cost** | | **~$80-180/month** |

### Scaling paths
- **5M customers**: Distributed XGBoost (3 instances), DeepAR on ml.p3.8xlarge → ~5-8x cost
- **Real-time scoring**: SageMaker Serverless Inference + Feature Store online → +$50-200/month
- **Weekly retraining**: 4x compute cost, no architecture change

---

## 9. Files to Create

| File | Purpose |
|---|---|
| `infrastructure/cdk_stack.py` | AWS CDK — all resources (SageMaker, Glue, Lambda, API GW, Bedrock, EventBridge, IAM) |
| `pipelines/feature_engineering.py` | PySpark Glue job — feature computation from Snowflake → Feature Store |
| `pipelines/sagemaker_pipeline.py` | SageMaker Pipeline DAG — orchestrates train/eval/register/infer workflow |
| `pipelines/training/churn_model.py` | XGBoost churn model training script |
| `pipelines/training/block_model.py` | XGBoost block model training script |
| `pipelines/training/revenue_model.py` | DeepAR revenue model training config |
| `pipelines/evaluation/evaluate.py` | Model evaluation — PR-AUC, MAPE, calibration |
| `genai/query_orchestrator.py` | Lambda — NL what-if analysis (Bedrock + Snowflake) |
| `genai/system_prompt.txt` | Claude system prompt with schema knowledge + few-shot examples |
| `snowflake/predictions_schema.sql` | DDL for PREDICTIONS schema tables and views |
| `frontend/what-if-widget/` | React chat widget for PowerBI embedding |

## 10. Verification Plan

1. **Feature pipeline**: Run Glue job on a sample of 1000 customers; validate feature distributions against manually computed values in Snowflake
2. **Model training**: Train on 80% data, evaluate on 20% holdout; confirm PR-AUC > 0.7 for classifiers, MAPE < 15% for revenue
3. **Batch inference**: Run on full customer set; verify predictions land in Snowflake PREDICTIONS schema via Snowpipe
4. **GenAI layer**: Test 10 what-if queries covering different scenario types; verify SQL correctness and response quality
5. **Dashboard**: Confirm PowerBI/Tableau refresh picks up prediction data; validate aggregate roll-ups match customer-level sums
6. **End-to-end**: Trigger full pipeline via EventBridge; monitor CloudWatch logs for completion; compare next-month predictions against actuals after billing close
