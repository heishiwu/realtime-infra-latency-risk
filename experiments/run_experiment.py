"""Run the full reproducible experiment.

Execute from the repository root:

    python experiments/run_experiment.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.baseline import build_baseline_model
from src.data_generator import GeneratorConfig, generate_telemetry
from src.evaluation import evaluate_classifier, metrics_to_frame, prediction_frame
from src.model import build_improved_model
from src.preprocessing import add_temporal_features, get_feature_columns, time_ordered_split
from src.visualization import plot_curves, plot_feature_importance, plot_latency_example


def main() -> None:
    output_dir = ROOT / "outputs"
    output_dir.mkdir(parents=True, exist_ok=True)

    config = GeneratorConfig(n_services=8, n_steps=900, random_state=42)
    raw = generate_telemetry(config)
    data = add_temporal_features(raw)

    baseline_features = get_feature_columns(data, use_temporal_features=False)
    improved_features = get_feature_columns(data, use_temporal_features=True)

    Xb_train, Xb_test, y_train, y_test, _, test_meta = time_ordered_split(data, baseline_features)
    Xi_train, Xi_test, _, _, _, _ = time_ordered_split(data, improved_features)

    baseline = build_baseline_model()
    improved = build_improved_model(random_state=42)

    baseline.fit(Xb_train, y_train)
    improved.fit(Xi_train, y_train)

    metrics = {
        "baseline_logistic_regression": evaluate_classifier(baseline, Xb_test, y_test),
        "improved_temporal_extra_trees": evaluate_classifier(improved, Xi_test, y_test),
    }
    metrics_df = metrics_to_frame(metrics)
    metrics_df.to_csv(output_dir / "metrics.csv", index=False)

    pred_baseline = prediction_frame(
        "baseline_logistic_regression", baseline, Xb_test, y_test, test_meta
    )
    pred_improved = prediction_frame(
        "improved_temporal_extra_trees", improved, Xi_test, y_test, test_meta
    )
    predictions = pd.concat([pred_baseline, pred_improved], ignore_index=True)
    predictions.to_csv(output_dir / "predictions.csv", index=False)

    plot_curves(
        models={
            "baseline_logistic_regression": baseline,
            "improved_temporal_extra_trees": improved,
        },
        X_tests={
            "baseline_logistic_regression": Xb_test,
            "improved_temporal_extra_trees": Xi_test,
        },
        y_test=y_test,
        output_dir=output_dir,
    )
    plot_feature_importance(improved, improved_features, output_dir)
    plot_latency_example(data, predictions, output_dir, service_id=0)

    print("\nModel comparison")
    print("----------------")
    for _, row in metrics_df.iterrows():
        print(row["model"])
        for metric in ["accuracy", "precision", "recall", "f1", "roc_auc", "pr_auc"]:
            print(f"  {metric}: {row[metric]:.3f}")
        print()
    print(f"Saved outputs to: {output_dir}")


if __name__ == "__main__":
    main()
