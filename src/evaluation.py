"""Evaluation utilities for latency-risk prediction."""

from __future__ import annotations

from typing import Dict

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)


def evaluate_classifier(model, X_test: pd.DataFrame, y_test: pd.Series) -> Dict[str, float]:
    """Evaluate a classifier using threshold and ranking metrics."""
    y_pred = model.predict(X_test)
    if hasattr(model, "predict_proba"):
        y_score = model.predict_proba(X_test)[:, 1]
    else:
        y_score = model.decision_function(X_test)

    return {
        "accuracy": accuracy_score(y_test, y_pred),
        "precision": precision_score(y_test, y_pred, zero_division=0),
        "recall": recall_score(y_test, y_pred, zero_division=0),
        "f1": f1_score(y_test, y_pred, zero_division=0),
        "roc_auc": roc_auc_score(y_test, y_score),
        "pr_auc": average_precision_score(y_test, y_score),
    }


def metrics_to_frame(metrics: Dict[str, Dict[str, float]]) -> pd.DataFrame:
    """Convert nested metric dictionary to a clean dataframe."""
    rows = []
    for model_name, values in metrics.items():
        row = {"model": model_name}
        row.update(values)
        rows.append(row)
    return pd.DataFrame(rows)


def prediction_frame(model_name: str, model, X_test: pd.DataFrame, y_test: pd.Series, metadata: pd.DataFrame) -> pd.DataFrame:
    """Build a dataframe containing model probabilities and true labels."""
    if hasattr(model, "predict_proba"):
        risk_score = model.predict_proba(X_test)[:, 1]
    else:
        raw = model.decision_function(X_test)
        risk_score = (raw - np.min(raw)) / (np.max(raw) - np.min(raw) + 1e-9)

    result = metadata[["timestamp", "service_id", "latency_ms", "latency_next_ms"]].copy()
    result["model"] = model_name
    result["true_label"] = y_test.values
    result["risk_score"] = risk_score
    result["predicted_label"] = (risk_score >= 0.5).astype(int)
    return result
