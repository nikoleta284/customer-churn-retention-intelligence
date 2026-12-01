import numpy as np
import pandas as pd
import pytest

from churn_intelligence.data import FEATURE_COLUMNS, generate_customers, validate_customers
from churn_intelligence.modeling import evaluate_classifier, f2_threshold
from churn_intelligence.monitoring import population_stability_index


def test_generator_is_reproducible_and_valid():
    first = generate_customers(500, seed=7)
    second = generate_customers(500, seed=7)
    pd.testing.assert_frame_equal(first, second)
    validate_customers(first)
    assert set(first["churn"].unique()).issubset({0, 1})
    assert first["customer_id"].is_unique
    assert len(FEATURE_COLUMNS) == 10


def test_generator_rejects_too_small_sample():
    with pytest.raises(ValueError):
        generate_customers(20)


def test_f2_threshold_and_metrics_are_bounded():
    y = pd.Series([0, 0, 1, 1, 1, 0, 1, 0])
    probabilities = np.array([0.1, 0.2, 0.9, 0.7, 0.8, 0.3, 0.65, 0.4])
    threshold = f2_threshold(y, probabilities)
    metrics = evaluate_classifier(y, probabilities, threshold)
    assert 0.05 <= threshold <= 0.95
    assert 0 <= metrics["recall"] <= 1
    assert len(metrics["confusion_matrix"]) == 2


def test_psi_is_low_for_identical_distribution_and_high_for_shift():
    reference = pd.Series(np.linspace(0, 100, 1000))
    same = population_stability_index(reference, reference)
    shifted = population_stability_index(reference, reference + 80)
    assert same < 1e-8
    assert shifted > same


def test_validate_customers_detects_missing_columns():
    frame = generate_customers(100).drop(columns=["contract_type"])
    with pytest.raises(ValueError, match="Missing required columns"):
        validate_customers(frame)
