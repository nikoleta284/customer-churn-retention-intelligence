# Customer Churn & Retention Intelligence

An end-to-end data science project that turns subscription churn data into an actionable retention workflow. It combines reproducible synthetic data generation, leakage-aware model selection, business-oriented thresholding, model explainability, batch scoring, drift monitoring, SQL KPIs, tests, and CI.

> **Portfolio case study.** The included data is fully synthetic and generated locally. No real customer information or external dataset is required.

## Business problem

A subscription business needs to identify customers who are likely to leave before renewal. A ranking alone is not enough: the retention team needs reliable probabilities, a practical contact list, and measurable performance indicators.

This project answers:
- Which customers are at elevated churn risk?
- Which behavioral and commercial signals are associated with churn?
- How many customers can the retention team contact under a fixed capacity?
- Does the model remain reliable when the customer population changes?

## Solution overview

1. Generate a deterministic, realistic customer-level dataset.
2. Split the data with stratification and compare Logistic Regression, Random Forest, and HistGradientBoosting using cross-validation ROC-AUC.
3. Select a decision threshold from out-of-fold predictions by maximizing F2, prioritizing churn recall without choosing the threshold on the test set.
4. Evaluate once on a held-out test set using ROC-AUC, PR-AUC, Brier score, precision, recall, F1, F2, and a confusion matrix.
5. Produce a ranked retention queue with probability, risk band, and action.
6. Monitor numerical feature drift with Population Stability Index (PSI).

## Architecture

```text
Synthetic generator -> validation -> feature pipeline -> CV model selection
                                                   |             |
                                                   v             v
                                             fitted model <- OOF threshold
                                                   |
                         +-------------------------+----------------------+
                         v                         v                      v
                  Test evaluation             Batch scoring         PSI monitoring
                         |                         |                      |
                         +-------------------------+----------------------+
                                                   v
                                            Reports / dashboard
```

## Tech stack

Python 3.11+, pandas, NumPy, scikit-learn, joblib, Streamlit, pytest, SQL, GitHub Actions.

## Quickstart

```bash
python -m venv .venv
# macOS / Linux
source .venv/bin/activate
# Windows PowerShell
# .venv\Scripts\Activate.ps1

pip install -e ".[dev]"
python -m churn_intelligence.train --rows 12000
python -m churn_intelligence.predict --input data/customers_scoring.csv --output reports/scored_customers.csv
streamlit run app.py
pytest -q
```

Training generates `data/customers.csv`, `models/churn_pipeline.joblib`, `models/metadata.json`, and evaluation artefacts under `reports/`. The scoring command expects a CSV with the same feature columns; the target and customer identifier are optional.

## Repository layout

```text
src/churn_intelligence/
  data.py          # deterministic synthetic dataset
  modeling.py      # preprocessing, CV, thresholding, evaluation
  monitoring.py    # PSI drift checks
  predict.py       # reusable batch scoring
  train.py         # reproducible training entry point
app.py             # Streamlit model and retention dashboard
sql/kpi_queries.sql
tests/
.github/workflows/ci.yml
```

## Modeling decisions

- **No target leakage:** identifiers are excluded; the target is never included in the feature matrix.
- **Stratified CV:** model selection is performed only on the training partition.
- **Out-of-fold thresholding:** the F2 threshold is derived from training OOF probabilities, not from test labels.
- **Probability quality:** Brier score complements ranking metrics.
- **Operational output:** customers are sorted by predicted risk, so a team can work through the top N cases.
- **Reproducibility:** fixed seeds, explicit artefact paths, and automated tests.

## Business interpretation

The risk queue is a prioritization aid, not an instruction to contact every customer. A production rollout should add campaign eligibility, contact fatigue, uplift testing, treatment cost, and retention outcome tracking. Correlation-based feature importance is not causal evidence.

## Limitations and next steps

The generated data is designed to exercise an ML workflow; its performance is not evidence of real-world churn accuracy. For production: replace the generator with a governed warehouse extract, add time-based validation, calibrate probabilities on a later period, evaluate uplift / incremental retention, and monitor fairness and data quality.

## License

MIT.
