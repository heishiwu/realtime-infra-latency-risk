"""Improved lightweight model for temporal infrastructure risk prediction."""

from __future__ import annotations

from sklearn.ensemble import ExtraTreesClassifier


def build_improved_model(random_state: int = 42) -> ExtraTreesClassifier:
    """Build an improved nonlinear temporal ensemble classifier.

    Extra Trees is used because it can capture nonlinear interactions among
    resource pressure, dependency stress, and recent latency changes while
    supporting class balancing for less frequent latency-risk events.
    """
    return ExtraTreesClassifier(
        n_estimators=100,
        max_depth=9,
        min_samples_leaf=4,
        class_weight="balanced",
        random_state=random_state,
        n_jobs=-1,
    )
