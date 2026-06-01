# Limitations

## Synthetic data

The telemetry is synthetic and does not represent a specific cloud provider, network operator, real-time platform, or production deployment. It is designed to support reproducible experimentation rather than operational claims.

## Simplified infrastructure behavior

The simulator includes multiple services, workload bursts, dependency degradation, and resource pressure, but it does not fully model service meshes, autoscaling policies, placement constraints, heterogeneous hardware, or network topology.

## Offline learning

The model is trained and evaluated offline. A real deployment would require online inference, monitoring integration, alert-routing logic, delayed-label handling, and model retraining procedures.

## Limited evaluation scope

The repository uses one synthetic data-generation configuration and one time-ordered train/test split. Broader evaluation would require multiple workload regimes, sensitivity analysis, and validation against real or public traces.

## Operational cost is not modeled

The evaluation reports classification and ranking metrics. It does not explicitly assign costs to missed risk events, false alarms, alert fatigue, or mitigation actions.

## Not a production system

This repository is a research prototype. It should not be used as a production monitoring or incident-response system without substantial validation, security review, operational testing, and integration work.
