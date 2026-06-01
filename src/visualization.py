"""Visualization utilities for experiment outputs."""

from __future__ import annotations

from pathlib import Path
from typing import Dict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.metrics import PrecisionRecallDisplay, RocCurveDisplay


def plot_curves(models: Dict[str, object], X_tests: Dict[str, pd.DataFrame], y_test: pd.Series, output_dir: Path) -> None:
    """Save ROC and precision-recall curves for all models."""
    output_dir.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(7, 5))
    for name, model in models.items():
        RocCurveDisplay.from_estimator(model, X_tests[name], y_test, name=name, ax=ax)
    ax.set_title("ROC curve: latency-risk prediction")
    fig.tight_layout()
    fig.savefig(output_dir / "roc_curve.png", dpi=160)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 5))
    for name, model in models.items():
        PrecisionRecallDisplay.from_estimator(model, X_tests[name], y_test, name=name, ax=ax)
    ax.set_title("Precision-recall curve: latency-risk prediction")
    fig.tight_layout()
    fig.savefig(output_dir / "precision_recall_curve.png", dpi=160)
    plt.close(fig)


def plot_feature_importance(model, feature_columns, output_dir: Path, top_n: int = 15) -> None:
    """Save a feature-importance plot for the improved model."""
    if not hasattr(model, "feature_importances_"):
        return
    importance = pd.DataFrame(
        {"feature": feature_columns, "importance": model.feature_importances_}
    ).sort_values("importance", ascending=False).head(top_n)

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.barh(importance["feature"][::-1], importance["importance"][::-1])
    ax.set_title("Top temporal risk features")
    ax.set_xlabel("Relative importance")
    fig.tight_layout()
    fig.savefig(output_dir / "feature_importance.png", dpi=160)
    plt.close(fig)


def plot_latency_example(df: pd.DataFrame, predictions: pd.DataFrame, output_dir: Path, service_id: int = 0) -> None:
    """Save a time-series example showing latency and predicted risk."""
    service = df[df["service_id"] == service_id].copy()
    pred = predictions[
        (predictions["service_id"] == service_id)
        & (predictions["model"] == "improved_temporal_extra_trees")
    ].copy()

    fig, ax1 = plt.subplots(figsize=(9, 5))
    ax1.plot(service["timestamp"], service["latency_ms"], label="latency_ms")
    ax1.set_xlabel("Time step")
    ax1.set_ylabel("Latency ms")
    ax1.set_title("Example service latency and predicted risk")

    ax2 = ax1.twinx()
    ax2.scatter(pred["timestamp"], pred["risk_score"], s=12, alpha=0.7, label="risk_score")
    ax2.set_ylabel("Predicted risk score")

    fig.tight_layout()
    fig.savefig(output_dir / "latency_timeseries_example.png", dpi=160)
    plt.close(fig)
