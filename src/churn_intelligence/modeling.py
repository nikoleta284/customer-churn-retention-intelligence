"""Leakage-aware model training and evaluation utilities."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    fbeta_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import (
    StratifiedKFold,
    cross_val_predict,
    cross_val_score,
    train_test_split,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from churn_intelligence.data import (
    CATEGORICAL_FEATURES,
    FEATURE_COLUMNS,
    NUMERIC_FEATURES,
)


@dataclass
class TrainingResult:
    model: Pipeline
    threshold: float
    model_name: str
    cv_scores: dict[str, float]
    metrics: dict[str, float | list[list[int]]]
    feature_importance: pd.DataFrame
    test_predictions: pd.DataFrame


def build_preprocessor() -> ColumnTransformer:
    numeric = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])
    categorical = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])
    return ColumnTransformer([
        ("numeric", numeric, NUMERIC_FEATURES),
        ("categorical", categorical, CATEGORICAL_FEATURES),
    ], remainder="drop")


def candidate_models(seed: int = 42) -> dict[str, object]:
    return {
        "logistic_regression": LogisticRegression(
            max_iter=1500, class_weight="balanced", random_state=seed
        ),
        "random_forest": RandomForestClassifier(
            n_estimators=300, min_samples_leaf=4, max_features="sqrt",
            class_weight="balanced_subsample", n_jobs=-1, random_state=seed
        ),
        "hist_gradient_boosting": HistGradientBoostingClassifier(
            max_iter=180, learning_rate=0.07, l2_regularization=2.0,
            max_leaf_nodes=15, random_state=seed
        ),
    }


def f2_threshold(y_true: pd.Series, probabilities: np.ndarray) -> float:
    """Choose an F2-optimal threshold from training-only out-of-fold probabilities."""
    candidates = np.linspace(0.05, 0.95, 91)
    scores = [
        fbeta_score(y_true, probabilities >= threshold, beta=2, zero_division=0)
        for threshold in candidates
    ]
    return float(candidates[int(np.argmax(scores))])


def evaluate_classifier(
    y_true: pd.Series, probabilities: np.ndarray, threshold: float
) -> dict[str, float | list[list[int]]]:
    predicted = (probabilities >= threshold).astype(int)
    matrix = confusion_matrix(y_true, predicted, labels=[0, 1])
    return {
        "roc_auc": float(roc_auc_score(y_true, probabilities)),
        "pr_auc": float(average_precision_score(y_true, probabilities)),
        "brier_score": float(brier_score_loss(y_true, probabilities)),
        "precision": float(precision_score(y_true, predicted, zero_division=0)),
        "recall": float(recall_score(y_true, predicted, zero_division=0)),
        "f1": float(f1_score(y_true, predicted, zero_division=0)),
        "f2": float(fbeta_score(y_true, predicted, beta=2, zero_division=0)),
        "threshold": float(threshold),
        "confusion_matrix": matrix.tolist(),
    }


def train_and_evaluate(
    frame: pd.DataFrame, seed: int = 42, test_size: float = 0.2
) -> TrainingResult:
    """Select by CV ROC-AUC, set threshold with OOF train predictions, test once."""
    X = frame[FEATURE_COLUMNS].copy()
    y = frame["churn"].astype(int)
    customer_ids = frame.get("customer_id", pd.Series(frame.index.astype(str), index=frame.index))
    X_train, X_test, y_train, y_test, _, ids_test = train_test_split(
        X, y, customer_ids, test_size=test_size, stratify=y, random_state=seed
    )
    cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=seed)
    cv_scores: dict[str, float] = {}
    fitted: dict[str, Pipeline] = {}

    for name, estimator in candidate_models(seed).items():
        pipeline = Pipeline([("preprocess", build_preprocessor()), ("model", estimator)])
        scores = cross_val_score(
            pipeline, X_train, y_train, cv=cv, scoring="roc_auc", n_jobs=1
        )
        cv_scores[name] = float(scores.mean())
        fitted[name] = pipeline

    model_name = max(cv_scores, key=cv_scores.get)
    selected = fitted[model_name]
    oof_probabilities = cross_val_predict(
        selected, X_train, y_train, cv=cv, method="predict_proba", n_jobs=1
    )[:, 1]
    threshold = f2_threshold(y_train, oof_probabilities)

    selected.fit(X_train, y_train)
    test_probabilities = selected.predict_proba(X_test)[:, 1]
    metrics = evaluate_classifier(y_test, test_probabilities, threshold)

    importance = permutation_importance(
        selected, X_test, y_test, n_repeats=5, random_state=seed,
        scoring="roc_auc", n_jobs=1
    )
    feature_importance = (
        pd.DataFrame({
            "feature": FEATURE_COLUMNS,
            "importance_mean": importance.importances_mean,
            "importance_std": importance.importances_std,
        })
        .sort_values("importance_mean", ascending=False)
        .reset_index(drop=True)
    )
    predictions = pd.DataFrame({
        "customer_id": ids_test.to_numpy(),
        "actual_churn": y_test.to_numpy(),
        "churn_probability": test_probabilities,
        "predicted_churn": (test_probabilities >= threshold).astype(int),
    })
    return TrainingResult(
        selected, threshold, model_name, cv_scores, metrics, feature_importance, predictions
    )
