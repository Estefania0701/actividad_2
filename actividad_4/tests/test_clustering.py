"""Automated tests for NEXUS Metro unsupervised K-Means clustering."""

from pathlib import Path

import joblib
import pandas as pd

from actividad_4.src.prepare_clustering_dataset import (
    CLUSTERING_COLUMNS,
    EXCLUDED_COLUMNS,
    OUTPUT_DATA_PATH,
)
from actividad_4.src.train_clustering import (
    CLUSTER_COLUMN,
    FEATURE_COLUMNS,
    K_RANGE,
    build_kmeans_pipeline,
    load_clustering_dataset,
    train_and_cluster,
)


def test_prepared_dataset_exists_and_has_expected_columns():
    """Prepared clustering dataset must exist, have expected columns, and have no nulls."""
    assert OUTPUT_DATA_PATH.exists(), "Prepared clustering dataset CSV does not exist."
    df = pd.read_csv(OUTPUT_DATA_PATH)
    assert len(df) > 0
    assert list(df.columns) == CLUSTERING_COLUMNS
    assert int(df.isna().sum().sum()) == 0


def test_congestion_level_and_excluded_columns_are_not_used():
    """Supervised labels and excluded fields must not appear in input features."""
    df = load_clustering_dataset()
    assert list(df.columns) == FEATURE_COLUMNS
    for excluded in EXCLUDED_COLUMNS:
        assert excluded not in df.columns
    assert "congestion_level" not in FEATURE_COLUMNS


def test_kmeans_pipeline_trains_and_predicts_all_records():
    """K-Means pipeline must train cleanly and assign a cluster to every record."""
    df = load_clustering_dataset().head(300)
    n_clusters = 3
    pipeline = build_kmeans_pipeline(n_clusters=n_clusters)
    labels = pipeline.fit_predict(df)

    assert len(labels) == len(df)
    assert set(labels).issubset(set(range(n_clusters)))


def test_clustering_workflow_selects_valid_k_and_saves_outputs(tmp_path: Path):
    """Full clustering workflow must select valid K, assign valid labels, and save files."""
    sample_path = tmp_path / "sample_clustering.csv"
    clustered_output_path = tmp_path / "nexus_metro_clustered.csv"
    model_output_path = tmp_path / "kmeans_model.joblib"

    full_df = load_clustering_dataset()
    full_df.iloc[::10].reset_index(drop=True).to_csv(sample_path, index=False)

    results = train_and_cluster(
        data_path=sample_path,
        clustered_output_path=clustered_output_path,
        model_output_path=model_output_path,
        k_values=K_RANGE,
        save_outputs=True,
    )

    best_k = results["best_k"]
    assert best_k in list(K_RANGE)
    assert set(results["silhouette_scores"].keys()) == set(K_RANGE)

    clustered_df = results["clustered_df"]
    assert len(clustered_df) == results["total_records"]
    assert CLUSTER_COLUMN in clustered_df.columns
    assert set(clustered_df[CLUSTER_COLUMN].unique()).issubset(set(range(best_k)))
    assert int(clustered_df[CLUSTER_COLUMN].isna().sum()) == 0

    assert clustered_output_path.exists()
    saved_df = pd.read_csv(clustered_output_path)
    assert len(saved_df) == len(clustered_df)
    assert list(saved_df.columns) == FEATURE_COLUMNS + [CLUSTER_COLUMN]

    assert model_output_path.exists()
    loaded_model = joblib.load(model_output_path)
    repredicted = loaded_model.predict(load_clustering_dataset(sample_path))
    assert len(repredicted) == len(clustered_df)
