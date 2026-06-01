# Real-Time Infrastructure Latency Risk Prototype

## Project overview

This repository is a focused research prototype for **AI-assisted real-time infrastructure monitoring**. It studies a narrow but practical problem: predicting short-horizon latency-risk events in a synthetic real-time infrastructure system using lightweight machine learning.

The prototype simulates service-level telemetry from a small distributed infrastructure environment, including request rate, CPU load, memory pressure, queue depth, packet loss, dependency health, and recent latency behavior. It compares a simple baseline classifier with an improved model that uses temporal rolling features and infrastructure-aware risk indicators.

This is not a production monitoring platform. It is a compact, reproducible research implementation designed to demonstrate how an AI method can be translated into a working technical prototype for real-time infrastructure reliability analysis.

## Research problem

Modern real-time infrastructure systems often experience latency degradation before outright failures occur. In practice, the warning signals may be weak: rising queue depth, increased dependency latency, packet loss, or bursty request traffic may appear separately before the system violates a latency threshold.

This repository addresses the following narrow research question:

> Can lightweight machine learning improve short-horizon prediction of latency-risk events in real-time infrastructure telemetry compared with a simple threshold-inspired baseline?

The prediction target is whether a service is likely to enter a high-latency risk state within the next time step, based on current and recent telemetry.

## Why the topic matters

Real-time infrastructure supports cloud services, edge applications, streaming systems, autonomous operations, payment systems, and other latency-sensitive environments. Even small delays can reduce service reliability or trigger cascading operational issues. A lightweight predictive model can help operators identify risk patterns before severe degradation occurs.

The repository focuses on a small, laptop-runnable implementation rather than a broad industry solution. It emphasizes reproducibility, interpretability, evaluation, and clear limitations.

## Repository structure

```text
realtime-infra-latency-risk/
  README.md
  requirements.txt
  LICENSE
  .gitignore
  src/
    data_generator.py
    preprocessing.py
    baseline.py
    model.py
    evaluation.py
    visualization.py
  experiments/
    run_experiment.py
  docs/
    methodology.md
    limitations.md
    research_positioning.md
  tests/
    test_basic.py
```

## Installation

Create and activate a virtual environment, then install dependencies:

```bash
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\\Scripts\\activate
pip install -r requirements.txt
```

## Quick start

Run the full reproducible experiment from the repository root:

```bash
python experiments/run_experiment.py
```

This will:

1. Generate synthetic real-time infrastructure telemetry.
2. Build temporal rolling features.
3. Train a baseline logistic-regression classifier.
4. Train an improved balanced extra-trees temporal ensemble.
5. Evaluate both models using accuracy, precision, recall, F1, ROC-AUC, and PR-AUC.
6. Save plots and result files under `outputs/`.

## Methodology summary

The prototype uses synthetic telemetry because real production infrastructure logs are often private, security-sensitive, and difficult to share. The generator creates multiple services with different load patterns, dependency behavior, periodic traffic, random spikes, and degradation events. A latency-risk label is derived from the next-step latency state, making the task a short-horizon prediction problem.

Two methods are compared:

- **Baseline method:** logistic regression using current-step telemetry features.
- **Improved method:** balanced extra-trees ensemble using current telemetry plus rolling means, rolling standard deviations, lag features, and engineered risk indicators.

The improved method is intended to capture short-term temporal dynamics and nonlinear infrastructure interactions while remaining lightweight enough to run quickly on a laptop.

## Example output

After running the experiment, the console will print a table similar to:

```text
Model comparison
----------------
baseline_logistic_regression
  accuracy: 0.669
  precision: 0.155
  recall: 0.549
  f1: 0.242
  roc_auc: 0.652
  pr_auc: 0.221

improved_temporal_extra_trees
  accuracy: 0.799
  precision: 0.224
  recall: 0.439
  f1: 0.296
  roc_auc: 0.660
  pr_auc: 0.229
```

Exact values may vary slightly depending on the Python and library versions, but the random seed is fixed for reproducibility.

Generated artifacts include:

```text
outputs/metrics.csv
outputs/predictions.csv
outputs/roc_curve.png
outputs/precision_recall_curve.png
outputs/feature_importance.png
outputs/latency_timeseries_example.png
```

## Limitations

- The telemetry data is synthetic and does not represent a specific real infrastructure provider.
- The model does not perform online learning or real streaming inference.
- The simulated infrastructure has simplified service dependencies.
- The improved method is lightweight and interpretable, but it is not a substitute for a full production reliability engineering system.
- Evaluation is limited to one generated dataset and one train/test split.

## Future work

Future extensions could include:

- Online learning with delayed labels.
- Service dependency graph features.
- Drift detection for changing workload regimes.
- Cost-sensitive evaluation for false negatives and false positives.
- Integration with public benchmark traces where licensing permits.
- Lightweight alert-ranking interfaces for infrastructure operators.

## Disclaimer

This repository is a research prototype. It is intended for experimentation, reproducibility, and technical demonstration. It should not be used as a production monitoring, alerting, or incident-response system without extensive validation on real operational data.
