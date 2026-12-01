"""Batch scoring entry point for new customer snapshots."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import pandas as pd

from churn_intelligence.data import FEATURE_COLUMNS, validate_customers


def score_customers(
    frame: pd.DataFrame,
    model_path: str | Path = "models/churn_pipeline.joblib",
    metadata_path: str | Path = "models/metadata.json",
) -> pd.DataFrame:
    with Path(metadata_path).open(encoding="utf-8") as file:
        metadata = json.load(file)
    model = joblib.load(model_path)
    validate_customers(frame, require_target=False)
    scored = frame.copy()
    probabilities = model.predict_proba(scored[FEATURE_COLUMNS])[:, 1]
    threshold = float(metadata["threshold"])
    scored["churn_probability"] = probabilities
    scored["risk_band"] = pd.cut(
        probabilities, bins=[-0.001, 0.25, 0.50, 0.75, 1.001],
        labels=["low", "medium", "high", "critical"],
    ).astype(str)
    scored["recommended_action"] = scored["risk_band"].map({
        "low": "standard_journey",
        "medium": "proactive_check_in",
        "high": "retention_offer",
        "critical": "priority_human_outreach",
    })
    scored["model_flag"] = (probabilities >= threshold).astype(int)
    return scored.sort_values("churn_probability", ascending=False).reset_index(drop=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Score a customer CSV with a trained churn model.")
    parser.add_argument("--input", required=True, help="CSV with the model feature columns.")
    parser.add_argument("--output", default="reports/scored_customers.csv")
    args = parser.parse_args()
    result = score_customers(pd.read_csv(args.input))
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(output, index=False)
    print(f"Scored {len(result):,} customers -> {output}")


if __name__ == "__main__":
    main()
