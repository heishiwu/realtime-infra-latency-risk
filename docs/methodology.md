# Methodology

## Objective

The objective is to evaluate whether lightweight machine learning can improve short-horizon latency-risk prediction in a real-time infrastructure setting. The task is intentionally narrow: predict whether a service will enter a high-latency state at the next time step.

## Data generation

The repository uses synthetic telemetry because real infrastructure traces often contain sensitive operational details. The generator simulates multiple services over time and produces the following signals:

- request rate
- CPU load
- memory pressure
- queue depth
- dependency latency
- packet loss
- error rate
- observed latency
- traffic-spike indicator
- dependency-degradation indicator

The simulator combines periodic traffic, random workload spikes, resource saturation, dependency degradation, and stochastic noise. The label `latency_risk_next` is defined by whether the next-step latency exceeds a fixed risk threshold.

## Feature engineering

The baseline model uses only current-step telemetry. The improved model adds temporal and infrastructure-aware features:

- lag-1 values
- one-step deltas
- rolling means
- rolling standard deviations
- resource-pressure index
- dependency-stress index

These features are designed to represent recent changes in infrastructure behavior without using a heavy sequence model.

## Models

### Baseline: logistic regression

The baseline is a standardized logistic-regression classifier with balanced class weights. It is simple, transparent, and useful as a first comparison point.

### Improved method: temporal extra-trees ensemble

The improved model uses balanced extra-trees ensemble with temporal features. It can capture nonlinear interactions among workload, dependency health, queue buildup, packet loss, and recent latency changes while remaining lightweight enough for a laptop-scale experiment.

## Evaluation design

The experiment uses a time-ordered split. Earlier time steps are used for training and later time steps are used for testing. This avoids training on future observations and better reflects a monitoring scenario.

Metrics include:

- accuracy
- precision
- recall
- F1 score
- ROC-AUC
- PR-AUC

PR-AUC is included because latency-risk events may be less frequent than normal observations, making ranking quality important.

## Reproducibility

The generator uses a fixed random seed. Running the experiment creates the same structure of outputs under `outputs/`, including metrics, predictions, and plots.

## Interpretation

This prototype does not claim that the improved model will always outperform the baseline on real infrastructure data. Instead, it demonstrates a reproducible workflow for turning telemetry into a measurable latency-risk prediction task and comparing methods under controlled conditions.
