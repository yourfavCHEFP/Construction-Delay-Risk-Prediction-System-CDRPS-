import pandas as pd
import pytest
import json
from pathlib import Path

from CDRPS.src.preparation.risk_pipeline import (
    RiskPipelineError,
    run_risk_pipeline,
)


def test_numeric_pipeline_excludes_ids_and_computes_normalized_index():
    df = pd.DataFrame(
        {
            "Respondent Number": [1, 2, 3, 4, 5, 6],
            "Organization": ["A", "B", "C", "D", "E", "F"],
            "Gender": [1, 2, 1, 2, 1, 2],
            "Factor A": [1, 2, 3, 4, 5, 6],
            "Factor B": [10, 20, 30, 40, 50, 60],
            "PC1": [99, 98, 97, 96, 95, 94],
            "Cluster": [0, 1, 0, 1, 0, 1],
        }
    )

    result = run_risk_pipeline(df)

    assert result.included_columns == ["Factor A", "Factor B"]
    assert "Respondent Number" not in result.included_columns
    assert "PC1" not in result.included_columns
    assert "Cluster" not in result.included_columns
    assert result.df["Delay_Risk_Index"].between(0.0, 1.0).all()
    assert len(result.pca_explained_variance_ratio) == 2
    assert 0.0 <= result.pca_cumulative_variance <= 1.0


def test_exact_normalized_formula_and_mean_imputation():
    df = pd.DataFrame(
        {
            "Factor A": [1.0, None, 3.0, 4.0],
            "Factor B": [10.0, 20.0, 30.0, 40.0],
        }
    )

    result = run_risk_pipeline(df)

    # Mean of Factor A = 8/3 after imputation. Min=1, max=4.
    imputed_a = [1.0, 8.0 / 3.0, 3.0, 4.0]
    normalized_a = [(value - 1.0) / (4.0 - 1.0) for value in imputed_a]
    normalized_b = [0.0, 1.0 / 3.0, 2.0 / 3.0, 1.0]
    expected = [
        (a + b) / 2.0
        for a, b in zip(normalized_a, normalized_b)
    ]

    assert result.df["Delay_Risk_Index"].tolist() == pytest.approx(expected)


def test_all_missing_and_constant_columns_are_reported():
    df = pd.DataFrame(
        {
            "Factor A": [1.0, 2.0, 3.0, 4.0],
            "Factor B": [4.0, 4.0, 4.0, 4.0],
            "Factor C": [None, None, None, None],
            "Factor D": [2.0, 1.0, 3.0, 2.0],
        }
    )

    result = run_risk_pipeline(df)

    assert result.all_missing_columns == ["Factor C"]
    assert result.constant_columns == ["Factor B"]
    assert result.included_columns == ["Factor A", "Factor D"]


def test_empty_text_only_and_too_few_features_are_actionable():
    with pytest.raises(RiskPipelineError, match="no rows"):
        run_risk_pipeline(pd.DataFrame())

    with pytest.raises(RiskPipelineError, match="numeric columns"):
        run_risk_pipeline(pd.DataFrame({"name": ["Alice", "Bob"], "note": ["x", "y"]}))

    with pytest.raises(RiskPipelineError, match="two non-constant"):
        run_risk_pipeline(pd.DataFrame({"Factor A": [1, 1, 1], "Factor B": [2, 3, 4]}))


def test_duplicate_headers_and_sampling_are_actionable():
    df = pd.DataFrame([[1, 2, 3, 4]], columns=["A", "B", "C", "C"])
    with pytest.raises(RiskPipelineError, match="duplicate"):
        run_risk_pipeline(df)

    df = pd.DataFrame({"A": range(7000), "B": range(7000)})
    result = run_risk_pipeline(df, sample_rows=5000)
    assert len(result.df) == 5000
    assert any("5000" in note for note in result.notes)


def test_kmeans_selection_is_reproducible():
    df = pd.DataFrame(
        {
            "A": [1, 1, 1, 4, 4, 5, 8, 8, 9, 9],
            "B": [1, 2, 1, 4, 5, 4, 8, 9, 8, 9],
        }
    )

    first = run_risk_pipeline(df)
    second = run_risk_pipeline(df)

    assert first.n_clusters == second.n_clusters
    assert first.df["Cluster"].tolist() == second.df["Cluster"].tolist()
    assert first.cluster_k_selection["selected_k"] in (2, 3, 4, 5)


def test_model_metadata_excludes_historical_synthetic_target_metrics():
    metadata_path = (
        Path(__file__).resolve().parents[2] / "CDRPS" / "models" / "metadata.json"
    )
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))

    assert "metrics" not in metadata
    status = metadata["_data_status"]
    assert status["artifact_enabled_in_app"] is False
    assert status["artifact_current_index_compatible"] is False
    assert "legacy raw-mean synthetic target" in status["risk_index_status"]
