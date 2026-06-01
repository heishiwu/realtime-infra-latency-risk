"""Preprocessing and feature engineering utilities."""

from __future__ import annotations

from typing import List, Tuple

import pandas as pd
from sklearn.model_selection import train_test_split

TARGET_COLUMN = "latency_risk_next"
ID_COLUMNS = ["timestamp", "service_id", "latency_next_ms"]
CURRENT_FEATURES = [
    "request_rate",
    "cpu_load",
    "memory_pressure",
    "queue_depth",
    "dependency_latency_ms",
    "packet_loss",
    "error_rate",
    "latency_ms",
    "traffic_spike",
    "dependency_degraded",
]


def add_temporal_features(df: pd.DataFrame, windows: Tuple[int, ...] = (3, 6, 12)) -> pd.DataFrame:
    """Add rolling and lag features within each service time series."""
    data = df.sort_values(["service_id", "timestamp"]).copy()
    base_cols = [
        "request_rate",
        "cpu_load",
        "queue_depth",
        "dependency_latency_ms",
        "packet_loss",
        "error_rate",
        "latency_ms",
    ]

    for col in base_cols:
        data[f"{col}_lag1"] = data.groupby("service_id")[col].shift(1)
        data[f"{col}_delta1"] = data[col] - data[f"{col}_lag1"]
        for window in windows:
            rolling = data.groupby("service_id")[col].rolling(window=window, min_periods=1)
            data[f"{col}_roll_mean_{window}"] = rolling.mean().reset_index(level=0, drop=True)
            data[f"{col}_roll_std_{window}"] = rolling.std().reset_index(level=0, drop=True).fillna(0)

    data["resource_pressure_index"] = (
        0.45 * data["cpu_load"]
        + 0.25 * data["memory_pressure"]
        + 0.20 * (data["queue_depth"] / (data["queue_depth"].max() + 1e-9))
        + 0.10 * (data["packet_loss"] / (data["packet_loss"].max() + 1e-9))
    )
    data["dependency_stress_index"] = (
        data["dependency_latency_ms"] / (data["dependency_latency_ms"].max() + 1e-9)
        + data["dependency_degraded"]
        + 2 * data["error_rate"]
    )
    data = data.bfill().fillna(0)
    return data


def get_feature_columns(df: pd.DataFrame, use_temporal_features: bool) -> List[str]:
    """Return feature columns for baseline or improved modeling."""
    excluded = set(ID_COLUMNS + [TARGET_COLUMN])
    if use_temporal_features:
        return [col for col in df.columns if col not in excluded]
    return CURRENT_FEATURES


def time_ordered_split(
    df: pd.DataFrame, feature_columns: List[str], test_size: float = 0.25
):
    """Split data by timestamp to avoid training on future observations."""
    cutoff = df["timestamp"].quantile(1 - test_size)
    train = df[df["timestamp"] <= cutoff].copy()
    test = df[df["timestamp"] > cutoff].copy()
    X_train = train[feature_columns]
    y_train = train[TARGET_COLUMN]
    X_test = test[feature_columns]
    y_test = test[TARGET_COLUMN]
    return X_train, X_test, y_train, y_test, train, test


def random_split_for_unit_tests(df: pd.DataFrame, feature_columns: List[str]):
    """Small helper used by tests where temporal leakage is not the focus."""
    return train_test_split(
        df[feature_columns], df[TARGET_COLUMN], test_size=0.25, random_state=42, stratify=df[TARGET_COLUMN]
    )
