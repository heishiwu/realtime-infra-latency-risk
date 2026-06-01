"""Synthetic telemetry generator for real-time infrastructure latency risk.

The generator creates service-level time series for a small infrastructure
system. It includes periodic workload, burst events, dependency degradation,
resource pressure, and latency labels.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class GeneratorConfig:
    """Configuration for synthetic infrastructure telemetry generation."""

    n_services: int = 8
    n_steps: int = 900
    random_state: int = 42
    latency_risk_threshold_ms: float = 130.0


def _smooth_random_walk(rng: np.random.Generator, n_steps: int, scale: float) -> np.ndarray:
    """Create a bounded random-walk component for slowly changing telemetry."""
    noise = rng.normal(0.0, scale, size=n_steps)
    walk = np.cumsum(noise)
    walk = (walk - walk.min()) / (walk.max() - walk.min() + 1e-9)
    return walk


def generate_telemetry(config: GeneratorConfig | None = None) -> pd.DataFrame:
    """Generate synthetic infrastructure telemetry.

    Parameters
    ----------
    config:
        Generator configuration. Defaults are intentionally small enough to run
        quickly on a laptop.

    Returns
    -------
    pandas.DataFrame
        Telemetry rows with one row per service and time step. The target column
        `latency_risk_next` indicates whether next-step latency exceeds the risk
        threshold.
    """
    if config is None:
        config = GeneratorConfig()

    rng = np.random.default_rng(config.random_state)
    frames: List[pd.DataFrame] = []

    for service_id in range(config.n_services):
        time_index = np.arange(config.n_steps)
        service_capacity = rng.uniform(0.85, 1.20)
        service_base_latency = rng.uniform(30, 65)
        traffic_phase = rng.uniform(0, 2 * np.pi)

        daily_pattern = 0.5 + 0.5 * np.sin(2 * np.pi * time_index / 144 + traffic_phase)
        short_pattern = 0.5 + 0.5 * np.sin(2 * np.pi * time_index / 37 + traffic_phase / 2)
        random_walk = _smooth_random_walk(rng, config.n_steps, scale=0.06)

        request_rate = 90 + 95 * daily_pattern + 35 * short_pattern + 35 * random_walk
        request_rate += rng.normal(0, 10, size=config.n_steps)

        spike_mask = rng.random(config.n_steps) < 0.025
        spike_magnitude = rng.uniform(50, 150, size=config.n_steps) * spike_mask
        request_rate = np.maximum(10, request_rate + spike_magnitude)

        cpu_load = request_rate / (255 * service_capacity) + rng.normal(0, 0.04, config.n_steps)
        cpu_load += 0.22 * spike_mask
        cpu_load = np.clip(cpu_load, 0, 1.4)

        memory_pressure = 0.35 + 0.25 * random_walk + rng.normal(0, 0.05, config.n_steps)
        memory_pressure += 0.10 * (cpu_load > 0.85)
        memory_pressure = np.clip(memory_pressure, 0, 1.2)

        dependency_latency_ms = 28 + 22 * random_walk + rng.normal(0, 5, config.n_steps)
        dependency_degraded = rng.random(config.n_steps) < 0.035
        dependency_latency_ms += dependency_degraded * rng.uniform(35, 95, config.n_steps)
        dependency_latency_ms = np.maximum(5, dependency_latency_ms)

        packet_loss = rng.beta(1.1, 35, config.n_steps)
        packet_loss += 0.025 * dependency_degraded + 0.035 * spike_mask
        packet_loss = np.clip(packet_loss, 0, 0.25)

        queue_depth = 4 + 35 * np.maximum(cpu_load - 0.72, 0) + 0.12 * spike_magnitude
        queue_depth += 0.16 * dependency_latency_ms + rng.normal(0, 3, config.n_steps)
        queue_depth = np.maximum(0, queue_depth)

        error_rate = 0.005 + 0.025 * np.maximum(cpu_load - 0.85, 0)
        error_rate += 0.02 * dependency_degraded + 0.40 * packet_loss
        error_rate += rng.normal(0, 0.004, config.n_steps)
        error_rate = np.clip(error_rate, 0, 0.35)

        latency_ms = service_base_latency
        latency_ms += 42 * np.maximum(cpu_load - 0.65, 0)
        latency_ms += 1.15 * queue_depth
        latency_ms += 0.55 * dependency_latency_ms
        latency_ms += 320 * packet_loss
        latency_ms += rng.normal(0, 8, config.n_steps)
        latency_ms = np.maximum(10, latency_ms)

        df_service = pd.DataFrame(
            {
                "timestamp": time_index,
                "service_id": service_id,
                "request_rate": request_rate,
                "cpu_load": cpu_load,
                "memory_pressure": memory_pressure,
                "queue_depth": queue_depth,
                "dependency_latency_ms": dependency_latency_ms,
                "packet_loss": packet_loss,
                "error_rate": error_rate,
                "latency_ms": latency_ms,
                "traffic_spike": spike_mask.astype(int),
                "dependency_degraded": dependency_degraded.astype(int),
            }
        )
        frames.append(df_service)

    data = pd.concat(frames, ignore_index=True)
    data = data.sort_values(["service_id", "timestamp"]).reset_index(drop=True)
    data["latency_next_ms"] = data.groupby("service_id")["latency_ms"].shift(-1)
    data["latency_risk_next"] = (
        data["latency_next_ms"] > config.latency_risk_threshold_ms
    ).astype(int)
    data = data.dropna(subset=["latency_next_ms"]).reset_index(drop=True)
    return data


if __name__ == "__main__":
    sample = generate_telemetry()
    print(sample.head())
    print(sample["latency_risk_next"].value_counts(normalize=True))
