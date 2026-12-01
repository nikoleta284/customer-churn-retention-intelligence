"""Train, evaluate, and persist the churn decision-support model."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib

from churn_intelligence.data import FEATURE_COLUMNS, NUMERIC_FEATURES, generate_customers
from churn_intelligence.modeling import train_and_evaluate


def run_training(rows: int = 12_000, seed: int = 42) -> dict:
    root = Path.cwd()
    data_dir, model_dir, report_dir = root / "data", root / "models", root / "reports"
    for directory in (data_dir, model_dir, report_dir):
        directory.mkdir(parents=True, exist_ok=True)

    customers = generate_customers(rows, seed)
    customers.to_csv(data_dir / "customers.csv", index=False)
    result = train_and_evaluate(customers, seed=seed)
    joblib.dump(result.model, model_dir / "churn_pipeline.joblib", compress=3)
    metadata = {
        "model_name": result.model_name,
        "threshold": result.threshold,
        "feature_columns": FEATURE_COLUMNS,
        "numeric_features": NUMERIC_FEATURES,
        "cv_roc_auc": result.cv_scores,
        "test_metrics": result.metrics,
        "seed": seed,
        "rows": rows,
        "synthetic_data": True,
    }
    (model_dir / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    result.feature_importance.to_csv(report_dir / "feature_importance.csv", index=False)
    result.test_predictions.to_csv(report_dir / "test_predictions.csv", index=False)
    # Keep a sample reference population for later drift comparisons.
    customers[NUMERIC_FEATURES].sample(
        n=min(1000, len(customers)), random_state=seed
    ).to_csv(model_dir / "reference_features.csv", index=False)
    (report_dir / "metrics.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    return metadata


def main() -> None:
    parser = argparse.ArgumentParser(description="Train the churn intelligence pipeline.")
    parser.add_argument("--rows", type=int, default=12_000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    print(json.dumps(run_training(args.rows, args.seed), indent=2))


if __name__ == "__main__":
    main()
