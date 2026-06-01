"""Baseline model for latency-risk prediction."""

from __future__ import annotations

from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


def build_baseline_model() -> Pipeline:
    """Build a simple logistic-regression baseline.

    The baseline intentionally uses a standard linear classifier to represent a
    transparent first-pass risk model using current telemetry only.
    """
    return Pipeline(
        steps=[
            ("scaler", StandardScaler()),
            ("classifier", LogisticRegression(max_iter=1000, class_weight="balanced")),
        ]
    )
