import pytest

from CDRPS.prediction_pipeline import categorize_risk

@pytest.mark.parametrize(
    "score, expected",
    [
        (0.0, "Illustrative Low Synthetic Composite"),
        (0.33, "Illustrative Low Synthetic Composite"),
        (0.34, "Illustrative Medium Synthetic Composite"),
        (0.66, "Illustrative Medium Synthetic Composite"),
        (0.67, "Illustrative High Synthetic Composite"),
        (1.0, "Illustrative High Synthetic Composite"),
        (-1.0, "Illustrative Low Synthetic Composite"),
    ],
)
def test_categorize_risk_buckets(score, expected):
    assert categorize_risk(score) == expected