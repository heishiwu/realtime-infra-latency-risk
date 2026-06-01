from src.baseline import build_baseline_model
from src.data_generator import GeneratorConfig, generate_telemetry
from src.model import build_improved_model
from src.preprocessing import add_temporal_features, get_feature_columns, random_split_for_unit_tests


def test_data_generator_outputs_expected_columns():
    df = generate_telemetry(GeneratorConfig(n_services=2, n_steps=50, random_state=7))
    expected = {"timestamp", "service_id", "latency_ms", "latency_risk_next"}
    assert expected.issubset(df.columns)
    assert len(df) == 2 * 49
    assert set(df["latency_risk_next"].unique()).issubset({0, 1})


def test_temporal_features_are_added():
    df = generate_telemetry(GeneratorConfig(n_services=2, n_steps=60, random_state=8))
    features = add_temporal_features(df)
    assert "latency_ms_lag1" in features.columns
    assert "resource_pressure_index" in features.columns
    assert "dependency_stress_index" in features.columns


def test_models_can_fit_small_dataset():
    df = generate_telemetry(GeneratorConfig(n_services=4, n_steps=120, random_state=9))
    df = add_temporal_features(df)

    baseline_features = get_feature_columns(df, use_temporal_features=False)
    X_train, X_test, y_train, _ = random_split_for_unit_tests(df, baseline_features)
    baseline = build_baseline_model()
    baseline.fit(X_train, y_train)
    assert len(baseline.predict(X_test)) == len(X_test)

    improved_features = get_feature_columns(df, use_temporal_features=True)
    X_train, X_test, y_train, _ = random_split_for_unit_tests(df, improved_features)
    improved = build_improved_model(random_state=9)
    improved.fit(X_train, y_train)
    assert len(improved.predict(X_test)) == len(X_test)
