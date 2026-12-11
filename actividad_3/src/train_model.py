"""Supervised learning pipeline for NEXUS Metro congestion classification.

This module loads the pre-generated synthetic training and test datasets,
builds a Scikit-learn preprocessing and DecisionTreeClassifier pipeline,
evaluates the model against a DummyClassifier baseline on the test set,
prints evaluation metrics, and persists the trained pipeline.
"""

from pathlib import Path
from typing import Any, Dict, Tuple

import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.tree import DecisionTreeClassifier

RANDOM_STATE = 42

ACTIVITY_ROOT = Path(__file__).resolve().parent.parent
TRAIN_DATA_PATH = ACTIVITY_ROOT / "data" / "nexus_metro_train.csv"
TEST_DATA_PATH = ACTIVITY_ROOT / "data" / "nexus_metro_test.csv"
MODEL_OUTPUT_PATH = ACTIVITY_ROOT / "models" / "decision_tree_model.joblib"

CATEGORICAL_FEATURES = ["line", "day_of_week", "weather_condition"]
NUMERIC_FEATURES = [
    "hour",
    "is_weekend",
    "passenger_demand",
    "station_occupancy",
    "incident_count",
]
FEATURE_COLUMNS = CATEGORICAL_FEATURES + NUMERIC_FEATURES
TARGET_COLUMN = "congestion_level"
CLASS_LABELS = ["low", "medium", "high"]


def load_datasets(
    train_path: Path = TRAIN_DATA_PATH,
    test_path: Path = TEST_DATA_PATH,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Load training and test datasets from CSV files."""
    if not train_path.exists():
        raise FileNotFoundError(f"Training dataset not found: {train_path}")
    if not test_path.exists():
        raise FileNotFoundError(f"Test dataset not found: {test_path}")

    train_df = pd.read_csv(train_path)
    test_df = pd.read_csv(test_path)
    return train_df, test_df


def split_features_and_target(df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.Series]:
    """Separate predictor columns from the target column without data leakage."""
    missing_cols = [col for col in FEATURE_COLUMNS + [TARGET_COLUMN] if col not in df.columns]
    if missing_cols:
        raise ValueError(f"Missing required columns in dataset: {missing_cols}")

    features = df[FEATURE_COLUMNS].copy()
    target = df[TARGET_COLUMN].copy()
    return features, target


def build_preprocessor() -> ColumnTransformer:
    """Create the ColumnTransformer for categorical and numeric features."""
    return ColumnTransformer(
        transformers=[
            (
                "categorical",
                OneHotEncoder(handle_unknown="ignore"),
                CATEGORICAL_FEATURES,
            ),
            ("numeric", "passthrough", NUMERIC_FEATURES),
        ]
    )


def build_decision_tree_pipeline(
    random_state: int = RANDOM_STATE,
    max_depth: int = 6,
    min_samples_leaf: int = 20,
) -> Pipeline:
    """Build a Pipeline combining preprocessing and DecisionTreeClassifier."""
    return Pipeline(
        steps=[
            ("preprocessor", build_preprocessor()),
            (
                "classifier",
                DecisionTreeClassifier(
                    max_depth=max_depth,
                    min_samples_leaf=min_samples_leaf,
                    random_state=random_state,
                ),
            ),
        ]
    )


def build_baseline_pipeline(random_state: int = RANDOM_STATE) -> Pipeline:
    """Build a baseline DummyClassifier pipeline predicting the most frequent class."""
    return Pipeline(
        steps=[
            ("preprocessor", build_preprocessor()),
            (
                "classifier",
                DummyClassifier(strategy="most_frequent", random_state=random_state),
            ),
        ]
    )


def evaluate_model(
    model: Pipeline,
    X_test: pd.DataFrame,
    y_test: pd.Series,
) -> Dict[str, Any]:
    """Evaluate a trained classification pipeline exclusively on the test set."""
    y_pred = model.predict(X_test)

    return {
        "accuracy": float(accuracy_score(y_test, y_pred)),
        "precision_weighted": float(
            precision_score(y_test, y_pred, average="weighted", zero_division=0)
        ),
        "recall_weighted": float(
            recall_score(y_test, y_pred, average="weighted", zero_division=0)
        ),
        "f1_weighted": float(
            f1_score(y_test, y_pred, average="weighted", zero_division=0)
        ),
        "precision_macro": float(
            precision_score(y_test, y_pred, average="macro", zero_division=0)
        ),
        "recall_macro": float(
            recall_score(y_test, y_pred, average="macro", zero_division=0)
        ),
        "f1_macro": float(
            f1_score(y_test, y_pred, average="macro", zero_division=0)
        ),
        "confusion_matrix": confusion_matrix(y_test, y_pred, labels=CLASS_LABELS),
        "classification_report": classification_report(
            y_test, y_pred, labels=CLASS_LABELS, digits=4, zero_division=0
        ),
        "predictions": y_pred,
    }


def save_model(model: Pipeline, output_path: Path = MODEL_OUTPUT_PATH) -> Path:
    """Persist the trained pipeline to disk using joblib."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, output_path)
    return output_path


def print_evaluation_results(
    train_rows: int,
    test_rows: int,
    dt_metrics: Dict[str, Any],
    baseline_metrics: Dict[str, Any],
    model_path: Path,
) -> None:
    """Display training summary, baseline comparison, and test metrics in console."""
    print("=" * 70)
    print("NEXUS METRO - DECISION TREE CONGESTION CLASSIFIER")
    print("=" * 70)
    print(f"Training samples : {train_rows}")
    print(f"Test samples     : {test_rows}")
    print(f"Features ({len(FEATURE_COLUMNS)})     : {', '.join(FEATURE_COLUMNS)}")
    print(f"Target           : {TARGET_COLUMN} ({', '.join(CLASS_LABELS)})")
    print(f"Random state     : {RANDOM_STATE}")
    print()

    print("-" * 70)
    print("BASELINE COMPARISON (DummyClassifier - most_frequent)")
    print("-" * 70)
    print(f"Baseline Accuracy          : {baseline_metrics['accuracy']:.4f}")
    print(f"Baseline Precision (wght)  : {baseline_metrics['precision_weighted']:.4f}")
    print(f"Baseline Recall (wght)     : {baseline_metrics['recall_weighted']:.4f}")
    print(f"Baseline F1-score (wght)   : {baseline_metrics['f1_weighted']:.4f}")
    print()

    print("-" * 70)
    print("DECISION TREE TEST METRICS")
    print("-" * 70)
    print(f"Accuracy                   : {dt_metrics['accuracy']:.4f}")
    print(f"Precision (weighted)       : {dt_metrics['precision_weighted']:.4f}")
    print(f"Recall (weighted)          : {dt_metrics['recall_weighted']:.4f}")
    print(f"F1-score (weighted)        : {dt_metrics['f1_weighted']:.4f}")
    print(f"Precision (macro)          : {dt_metrics['precision_macro']:.4f}")
    print(f"Recall (macro)             : {dt_metrics['recall_macro']:.4f}")
    print(f"F1-score (macro)           : {dt_metrics['f1_macro']:.4f}")

    accuracy_gain = dt_metrics["accuracy"] - baseline_metrics["accuracy"]
    f1_gain = dt_metrics["f1_weighted"] - baseline_metrics["f1_weighted"]
    print(f"Accuracy gain vs baseline  : {accuracy_gain:+.4f}")
    print(f"F1-score gain vs baseline  : {f1_gain:+.4f}")
    print()

    print("-" * 70)
    print(f"CONFUSION MATRIX (rows=true, cols=pred; order={CLASS_LABELS})")
    print("-" * 70)
    cm_df = pd.DataFrame(
        dt_metrics["confusion_matrix"],
        index=[f"true_{label}" for label in CLASS_LABELS],
        columns=[f"pred_{label}" for label in CLASS_LABELS],
    )
    print(cm_df.to_string())
    print()

    print("-" * 70)
    print("CLASSIFICATION REPORT BY CATEGORY")
    print("-" * 70)
    print(dt_metrics["classification_report"])
    print(f"Trained model saved to: {model_path}")
    print("=" * 70)


def train_and_evaluate(
    train_path: Path = TRAIN_DATA_PATH,
    test_path: Path = TEST_DATA_PATH,
    model_output_path: Path = MODEL_OUTPUT_PATH,
    save_artifact: bool = True,
) -> Dict[str, Any]:
    """Run the full training, baseline comparison, evaluation, and saving workflow."""
    train_df, test_df = load_datasets(train_path=train_path, test_path=test_path)
    X_train, y_train = split_features_and_target(train_df)
    X_test, y_test = split_features_and_target(test_df)

    dt_pipeline = build_decision_tree_pipeline(random_state=RANDOM_STATE)
    dt_pipeline.fit(X_train, y_train)

    baseline_pipeline = build_baseline_pipeline(random_state=RANDOM_STATE)
    baseline_pipeline.fit(X_train, y_train)

    dt_metrics = evaluate_model(dt_pipeline, X_test, y_test)
    baseline_metrics = evaluate_model(baseline_pipeline, X_test, y_test)

    saved_path = model_output_path
    if save_artifact:
        saved_path = save_model(dt_pipeline, output_path=model_output_path)

    return {
        "model": dt_pipeline,
        "baseline_model": baseline_pipeline,
        "dt_metrics": dt_metrics,
        "baseline_metrics": baseline_metrics,
        "train_rows": len(X_train),
        "test_rows": len(X_test),
        "model_path": saved_path,
    }


def main() -> None:
    """Entry point for CLI execution via `python -m actividad_3.src.train_model`."""
    results = train_and_evaluate()
    print_evaluation_results(
        train_rows=results["train_rows"],
        test_rows=results["test_rows"],
        dt_metrics=results["dt_metrics"],
        baseline_metrics=results["baseline_metrics"],
        model_path=results["model_path"],
    )


if __name__ == "__main__":
    main()
