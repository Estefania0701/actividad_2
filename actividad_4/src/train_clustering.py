"""Unsupervised learning pipeline for NEXUS Metro using K-Means clustering.

This module loads the prepared synthetic dataset, builds a Scikit-learn
Pipeline with StandardScaler for numeric features and OneHotEncoder for
categorical features, evaluates K-Means for K in [2, 6] using the Silhouette
coefficient, trains the final model with the best K, assigns numeric cluster
labels (0, 1, ...), and exports the clustered dataset and trained model.
"""

from pathlib import Path
from typing import Any, Dict, List, Tuple

import joblib
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.compose import ColumnTransformer
from sklearn.metrics import silhouette_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

RANDOM_STATE = 42
K_RANGE = range(2, 7)

ACTIVITY_ROOT = Path(__file__).resolve().parent.parent
INPUT_DATA_PATH = ACTIVITY_ROOT / "data" / "nexus_metro_clustering_dataset.csv"
CLUSTERED_DATA_PATH = ACTIVITY_ROOT / "data" / "nexus_metro_clustered.csv"
MODEL_OUTPUT_PATH = ACTIVITY_ROOT / "models" / "kmeans_model.joblib"

CATEGORICAL_FEATURES = ["line", "weather_condition"]
NUMERIC_FEATURES = [
    "hour",
    "is_weekend",
    "passenger_demand",
    "station_occupancy",
    "incident_count",
]
FEATURE_COLUMNS = CATEGORICAL_FEATURES + NUMERIC_FEATURES
CLUSTER_COLUMN = "cluster"


def load_clustering_dataset(data_path: Path = INPUT_DATA_PATH) -> pd.DataFrame:
    """Load the prepared clustering dataset and validate its columns."""
    if not data_path.exists():
        raise FileNotFoundError(f"Clustering dataset not found: {data_path}")

    df = pd.read_csv(data_path)

    if "congestion_level" in df.columns:
        raise ValueError("Supervised label 'congestion_level' must not be in clustering data.")

    missing_cols = [col for col in FEATURE_COLUMNS if col not in df.columns]
    if missing_cols:
        raise ValueError(f"Missing required columns in dataset: {missing_cols}")

    if int(df[FEATURE_COLUMNS].isna().sum().sum()) > 0:
        raise ValueError("Clustering dataset contains null values.")

    return df[FEATURE_COLUMNS].copy()


def build_preprocessor() -> ColumnTransformer:
    """Create ColumnTransformer with StandardScaler and OneHotEncoder."""
    return ColumnTransformer(
        transformers=[
            ("numeric", StandardScaler(), NUMERIC_FEATURES),
            (
                "categorical",
                OneHotEncoder(handle_unknown="ignore"),
                CATEGORICAL_FEATURES,
            ),
        ]
    )


def build_kmeans_pipeline(
    n_clusters: int,
    random_state: int = RANDOM_STATE,
) -> Pipeline:
    """Build a Scikit-learn Pipeline combining preprocessing and KMeans."""
    return Pipeline(
        steps=[
            ("preprocessor", build_preprocessor()),
            (
                "kmeans",
                KMeans(
                    n_clusters=n_clusters,
                    random_state=random_state,
                    n_init=10,
                ),
            ),
        ]
    )


def evaluate_k_values(
    features: pd.DataFrame,
    k_values: List[int] | range = K_RANGE,
    random_state: int = RANDOM_STATE,
) -> Tuple[int, Dict[int, float]]:
    """Evaluate K-Means for candidate K values using the Silhouette score."""
    preprocessor = build_preprocessor()
    transformed_features = preprocessor.fit_transform(features)

    silhouette_scores: Dict[int, float] = {}
    for k in k_values:
        model = KMeans(n_clusters=k, random_state=random_state, n_init=10)
        labels = model.fit_predict(transformed_features)
        score = float(silhouette_score(transformed_features, labels))
        silhouette_scores[k] = score

    best_k = max(silhouette_scores, key=lambda k: silhouette_scores[k])
    return best_k, silhouette_scores


def summarize_clusters(clustered_df: pd.DataFrame) -> Tuple[pd.Series, pd.DataFrame]:
    """Compute cluster record counts and numeric feature means per cluster."""
    cluster_counts = clustered_df[CLUSTER_COLUMN].value_counts().sort_index()
    cluster_means = (
        clustered_df.groupby(CLUSTER_COLUMN)[NUMERIC_FEATURES].mean().round(2)
    )
    return cluster_counts, cluster_means


def train_and_cluster(
    data_path: Path = INPUT_DATA_PATH,
    clustered_output_path: Path = CLUSTERED_DATA_PATH,
    model_output_path: Path = MODEL_OUTPUT_PATH,
    k_values: List[int] | range = K_RANGE,
    random_state: int = RANDOM_STATE,
    save_outputs: bool = True,
) -> Dict[str, Any]:
    """Run the full K-Means selection, training, assignment, and persistence workflow."""
    df = load_clustering_dataset(data_path)
    best_k, silhouette_scores = evaluate_k_values(
        df, k_values=k_values, random_state=random_state
    )

    final_pipeline = build_kmeans_pipeline(
        n_clusters=best_k, random_state=random_state
    )
    cluster_labels = final_pipeline.fit_predict(df)

    clustered_df = df.copy()
    clustered_df[CLUSTER_COLUMN] = cluster_labels.astype(int)

    cluster_counts, cluster_means = summarize_clusters(clustered_df)

    if save_outputs:
        clustered_output_path.parent.mkdir(parents=True, exist_ok=True)
        clustered_df.to_csv(clustered_output_path, index=False, encoding="utf-8")

        model_output_path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(final_pipeline, model_output_path)

    return {
        "total_records": len(clustered_df),
        "k_values": list(k_values),
        "silhouette_scores": silhouette_scores,
        "best_k": best_k,
        "cluster_counts": cluster_counts,
        "cluster_means": cluster_means,
        "clustered_df": clustered_df,
        "model": final_pipeline,
    }


def main() -> None:
    """CLI entry point for K-Means clustering training and reporting."""
    results = train_and_cluster()

    print("=== Agrupamiento No Supervisado K-Means (NEXUS Metro) ===")
    print(f"Total de registros procesados: {results['total_records']}")
    print(f"Valores de K evaluados: {results['k_values']}")
    print("\nCoeficiente de Silhouette por valor de K:")
    for k, score in results["silhouette_scores"].items():
        print(f"  K = {k}: {score:.4f}")

    print(f"\nCantidad de grupos seleccionada (mejor K): {results['best_k']}")

    print("\nCantidad de registros asignados a cada grupo:")
    for cluster_id, count in results["cluster_counts"].items():
        print(f"  Grupo {cluster_id}: {count} registros")

    print("\nPromedios de las variables numericas por grupo:")
    print(results["cluster_means"].to_string())

    print(f"\nResultados guardados en: {CLUSTERED_DATA_PATH}")
    print(f"Modelo guardado en: {MODEL_OUTPUT_PATH}")


if __name__ == "__main__":
    main()
