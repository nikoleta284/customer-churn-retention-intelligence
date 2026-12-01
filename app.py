"""Streamlit decision-support dashboard."""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import streamlit as st

from churn_intelligence.data import NUMERIC_FEATURES
from churn_intelligence.monitoring import drift_report
from churn_intelligence.predict import score_customers

st.set_page_config(page_title="Retention Intelligence", page_icon="📉", layout="wide")
st.title("Customer Churn & Retention Intelligence")
st.caption("Portfolio case study · synthetic subscription data · decision support, not causal inference")

model_path = Path("models/churn_pipeline.joblib")
metadata_path = Path("models/metadata.json")
reference_path = Path("models/reference_features.csv")
if not model_path.exists() or not metadata_path.exists() or not reference_path.exists():
    st.warning("No trained model found. Run python -m churn_intelligence.train first.")
    st.stop()

metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
metrics = metadata["test_metrics"]
a, b, c, d = st.columns(4)
a.metric("Test ROC-AUC", f'{metrics["roc_auc"]:.3f}')
b.metric("Test PR-AUC", f'{metrics["pr_auc"]:.3f}')
c.metric("Recall", f'{metrics["recall"]:.1%}')
d.metric("OOF F2 threshold", f'{metadata["threshold"]:.2f}')

customers_file = Path("data/customers.csv")
if not customers_file.exists():
    st.error("Training dataset missing. Re-run the training command.")
    st.stop()
customers = pd.read_csv(customers_file)
scored = score_customers(customers.drop(columns=["churn"], errors="ignore"))

st.subheader("Retention work queue")
high_risk = scored[scored["risk_band"].isin(["high", "critical"])]
st.write(f"{len(high_risk):,} customers are in the high / critical risk bands.")
st.dataframe(
    scored[["customer_id", "tenure_months", "contract_type", "monthly_charges",
            "churn_probability", "risk_band", "recommended_action"]].head(30),
    use_container_width=True,
)
st.download_button(
    "Download scored customer queue", scored.to_csv(index=False).encode("utf-8"),
    file_name="retention_queue.csv", mime="text/csv",
)

st.subheader("What drives model predictions?")
importance_path = Path("reports/feature_importance.csv")
if importance_path.exists():
    importance = pd.read_csv(importance_path).head(10).sort_values("importance_mean")
    st.bar_chart(importance.set_index("feature")["importance_mean"])

st.subheader("Population stability")
reference = pd.read_csv(reference_path)
current = customers[NUMERIC_FEATURES]
st.dataframe(drift_report(reference, current, NUMERIC_FEATURES), use_container_width=True)
st.info(
    "PSI is a univariate distribution-shift signal, not proof of model degradation. "
    "Validate against production labels and business outcomes before changing policy."
)
