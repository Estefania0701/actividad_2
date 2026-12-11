"""Automated tests for the NEXUS Metro supervised congestion classifier."""

from pathlib import Path

import joblib

from actividad_3.src.predict_congestion import (
    build_input_dataframe,
    predict_congestion_level,
)
from actividad_3.src.train_model import (
    CLASS_LABELS,
    FEATURE_COLUMNS,
    TARGET_COLUMN,
    build_decision_tree_pipeline,
    evaluate_model,
    load_datasets,
    split_features_and_target,
    train_and_evaluate,
)


def test_features_exclude_date_and_target():
    """Predictor features must exclude date and target to prevent data leakage."""
    train_df, test_df = load_datasets()
    X_train, y_train = split_features_and_target(train_df)
    X_test, y_test = split_features_and_target(test_df)

    assert list(X_train.columns) == FEATURE_COLUMNS
    assert list(X_test.columns) == FEATURE_COLUMNS
    assert "date" not in X_train.columns
    assert TARGET_COLUMN not in X_train.columns
    assert y_train.name == TARGET_COLUMN
    assert y_test.name == TARGET_COLUMN


def test_model_training_and_predictions():
    """The pipeline must train on available data and produce valid predictions."""
    train_df, test_df = load_datasets()
    X_train, y_train = split_features_and_target(train_df)
    X_test, _ = split_features_and_target(test_df)

    pipeline = build_decision_tree_pipeline()
    pipeline.fit(X_train, y_train)
    predictions = pipeline.predict(X_test)

    assert len(predictions) == len(X_test)
    assert set(predictions).issubset(set(CLASS_LABELS))


def test_training_and_evaluation_workflow(tmp_path: Path):
    """Full train_and_evaluate workflow must complete, save artifact, and beat baseline."""
    artifact_path = tmp_path / "decision_tree_model.joblib"
    results = train_and_evaluate(model_output_path=artifact_path, save_artifact=True)

    dt_metrics = results["dt_metrics"]
    baseline_metrics = results["baseline_metrics"]

    assert results["train_rows"] > 0
    assert results["test_rows"] > 0
    assert len(dt_metrics["predictions"]) == results["test_rows"]
    assert set(dt_metrics["predictions"]).issubset(set(CLASS_LABELS))

    assert 0.0 <= dt_metrics["accuracy"] <= 1.0
    assert 0.0 <= dt_metrics["precision_weighted"] <= 1.0
    assert 0.0 <= dt_metrics["recall_weighted"] <= 1.0
    assert 0.0 <= dt_metrics["f1_weighted"] <= 1.0
    assert dt_metrics["confusion_matrix"].shape == (len(CLASS_LABELS), len(CLASS_LABELS))
    assert dt_metrics["accuracy"] > baseline_metrics["accuracy"]

    assert artifact_path.exists()
    loaded_model = joblib.load(artifact_path)
    _, test_df = load_datasets()
    X_test, y_test = split_features_and_target(test_df)
    reloaded_metrics = evaluate_model(loaded_model, X_test, y_test)
    assert reloaded_metrics["accuracy"] == dt_metrics["accuracy"]


def test_interactive_prediction_helpers():
    """Input builder and prediction helper must return valid class and probabilities."""
    input_df = build_input_dataframe(
        line="Línea Central",
        hour=8,
        day_of_week="Monday",
        passenger_demand=850,
        station_occupancy=75.0,
        incident_count=1,
        weather_condition="rainy",
    )
    assert list(input_df.columns) == FEATURE_COLUMNS
    assert input_df.iloc[0]["is_weekend"] == 0

    weekend_df = build_input_dataframe(
        line="Línea Costera",
        hour=14,
        day_of_week="Sunday",
        passenger_demand=250,
        station_occupancy=25.0,
        incident_count=0,
        weather_condition="sunny",
    )
    assert weekend_df.iloc[0]["is_weekend"] == 1

    results = train_and_evaluate(save_artifact=False)
    prediction, probabilities = predict_congestion_level(results["model"], input_df)
    assert prediction in CLASS_LABELS
    assert set(probabilities.keys()) == set(CLASS_LABELS)
    assert abs(sum(probabilities.values()) - 1.0) < 1e-6

