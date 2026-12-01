"""Reproducible synthetic subscription data for the portfolio case study."""
from __future__ import annotations

import numpy as np
import pandas as pd

FEATURE_COLUMNS = [
    "tenure_months", "monthly_charges", "contract_type", "payment_method",
    "support_tickets_90d", "avg_usage_hours", "late_payments_6m",
    "discount_pct", "auto_pay", "region",
]
NUMERIC_FEATURES = [
    "tenure_months", "monthly_charges", "support_tickets_90d", "avg_usage_hours",
    "late_payments_6m", "discount_pct", "auto_pay",
]
CATEGORICAL_FEATURES = ["contract_type", "payment_method", "region"]


def generate_customers(n: int = 12_000, seed: int = 42) -> pd.DataFrame:
    """Generate a deterministic customer snapshot with a behavior-driven churn target."""
    if n < 100:
        raise ValueError("n must be at least 100 to support a meaningful train/test split.")

    rng = np.random.default_rng(seed)
    tenure = rng.integers(1, 73, size=n)
    contract = rng.choice(["monthly", "annual", "biennial"], size=n, p=[0.58, 0.29, 0.13])
    payment = rng.choice(
        ["card", "bank_transfer", "electronic_wallet"], size=n, p=[0.48, 0.27, 0.25]
    )
    auto_pay = rng.binomial(1, 0.58, size=n)
    tickets = np.clip(rng.poisson(1.0, size=n), 0, 9)
    late_payments = np.clip(rng.poisson(0.65, size=n), 0, 6)
    usage = np.clip(rng.gamma(shape=3.0, scale=12.0, size=n), 1, 140)
    monthly_charges = np.clip(
        rng.normal(68, 18, size=n) + (contract == "monthly") * 5, 15, 160
    )
    discount = np.where(
        contract == "biennial", rng.uniform(8, 25, size=n), rng.uniform(0, 15, size=n)
    )
    region = rng.choice(
        ["north", "south", "east", "west"], size=n, p=[0.24, 0.26, 0.25, 0.25]
    )

    # Latent propensity ensures the target is not a copy of any single feature.
    logit = (
        -2.15 + 1.05 * (contract == "monthly")
        + 0.48 * (payment == "electronic_wallet")
        + 0.34 * tickets + 0.43 * late_payments
        - 0.024 * tenure - 0.018 * (usage - 35)
        + 0.012 * (monthly_charges - 68) - 0.026 * discount
        - 0.48 * auto_pay + rng.normal(0, 0.42, size=n)
    )
    probability = 1.0 / (1.0 + np.exp(-logit))
    churn = rng.binomial(1, probability)

    return pd.DataFrame({
        "customer_id": [f"C{i:07d}" for i in range(1, n + 1)],
        "tenure_months": tenure,
        "monthly_charges": monthly_charges.round(2),
        "contract_type": contract,
        "payment_method": payment,
        "support_tickets_90d": tickets,
        "avg_usage_hours": usage.round(2),
        "late_payments_6m": late_payments,
        "discount_pct": discount.round(2),
        "auto_pay": auto_pay,
        "region": region,
        "churn": churn,
    })


def validate_customers(frame: pd.DataFrame, require_target: bool = True) -> None:
    """Fail fast when required fields are missing or values are malformed."""
    required = set(FEATURE_COLUMNS)
    if require_target:
        required.add("churn")
    missing = required.difference(frame.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")
    if frame.empty:
        raise ValueError("Dataset is empty.")
    if require_target and not set(frame["churn"].dropna().unique()).issubset({0, 1}):
        raise ValueError("churn must contain only 0/1 values.")
    if frame[FEATURE_COLUMNS].isna().any().any():
        raise ValueError("Feature columns contain missing values; investigate the source.")
