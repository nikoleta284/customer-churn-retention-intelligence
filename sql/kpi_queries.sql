-- PostgreSQL examples for an operational churn mart.
-- Expected table: analytics.customer_snapshot
-- Columns: snapshot_date, customer_id, churn, monthly_charges, contract_type,
--          churn_probability, predicted_churn, campaign_contacted, retained_30d.

-- 1) Monthly churn rate and recurring revenue exposed to churn.
SELECT
    date_trunc('month', snapshot_date)::date AS month,
    COUNT(*) AS customers,
    AVG(churn::int)::numeric(8,4) AS churn_rate,
    SUM(monthly_charges) FILTER (WHERE churn = 1) AS churned_monthly_revenue
FROM analytics.customer_snapshot
GROUP BY 1
ORDER BY 1;

-- 2) Precision / recall at the deployed decision threshold.
SELECT
    SUM((predicted_churn = 1 AND churn = 1)::int)::float
        / NULLIF(SUM((predicted_churn = 1)::int), 0) AS precision,
    SUM((predicted_churn = 1 AND churn = 1)::int)::float
        / NULLIF(SUM((churn = 1)::int), 0) AS recall
FROM analytics.customer_snapshot;

-- 3) Retention outcomes by risk band. Use a randomized holdout to estimate lift.
SELECT
    CASE
        WHEN churn_probability >= 0.75 THEN 'critical'
        WHEN churn_probability >= 0.50 THEN 'high'
        WHEN churn_probability >= 0.25 THEN 'medium'
        ELSE 'low'
    END AS risk_band,
    campaign_contacted,
    COUNT(*) AS customers,
    AVG(retained_30d::int)::numeric(8,4) AS retention_rate_30d
FROM analytics.customer_snapshot
GROUP BY 1, 2
ORDER BY 1, 2;
