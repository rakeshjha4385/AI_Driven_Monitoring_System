"""
Unit tests — Anomaly Detection
"""
import numpy as np
import pandas as pd
import pytest
from src.anomaly_detection.isolation_forest import IsolationForestDetector


@pytest.fixture
def sample_df():
    rng = np.random.default_rng(42)
    n = 200
    df = pd.DataFrame({
        "sales":          rng.normal(100, 15, n),
        "inventory":      rng.normal(500, 50, n),
        "price":          rng.normal(25, 3, n),
        "promotion_flag": rng.integers(0, 2, n).astype(float),
    })
    # Inject obvious outliers
    df.loc[0, "sales"] = 9999
    df.loc[1, "inventory"] = -9999
    return df


@pytest.fixture
def feature_cols():
    return ["sales", "inventory", "price", "promotion_flag"]


class TestIsolationForestDetector:
    def test_predict_returns_array(self, sample_df, feature_cols):
        det = IsolationForestDetector(contamination=0.05, random_state=42)
        X = sample_df[feature_cols].values
        det.train(X)
        preds = det.predict(X)
        assert len(preds) == len(sample_df)

    def test_predictions_are_binary(self, sample_df, feature_cols):
        det = IsolationForestDetector(contamination=0.05, random_state=42)
        X = sample_df[feature_cols].values
        det.train(X)
        preds = det.predict(X)
        unique = set(preds)
        assert unique.issubset({1, -1}), f"Unexpected prediction values: {unique}"

    def test_injected_outliers_detected(self, sample_df, feature_cols):
        det = IsolationForestDetector(contamination=0.05, random_state=42)
        X = sample_df[feature_cols].values
        det.train(X)
        preds = det.predict(X)
        assert preds[0] == -1, "Row 0 (sales=9999) should be flagged as anomaly"
        assert preds[1] == -1, "Row 1 (inventory=-9999) should be flagged as anomaly"

    def test_anomaly_count_within_range(self, sample_df, feature_cols):
        det = IsolationForestDetector(contamination=0.05, random_state=42)
        X = sample_df[feature_cols].values
        det.train(X)
        preds = det.predict(X)
        n_anomalies = (preds == -1).sum()
        assert 5 <= n_anomalies <= 15, f"Unexpected anomaly count: {n_anomalies}"

    def test_get_params_keys(self):
        det = IsolationForestDetector(contamination=0.1, n_estimators=50, random_state=7)
        params = det.get_params()
        assert "if_contamination" in params
        assert "if_n_estimators" in params
        assert "if_random_state" in params

    def test_get_params_values(self):
        det = IsolationForestDetector(contamination=0.1, n_estimators=50, random_state=7)
        params = det.get_params()
        assert params["if_contamination"] == 0.1
        assert params["if_n_estimators"] == 50
        assert params["if_random_state"] == 7

    def test_anomaly_scores_length(self, sample_df, feature_cols):
        det = IsolationForestDetector(contamination=0.05, random_state=42)
        X = sample_df[feature_cols].values
        det.train(X)
        scores = det.anomaly_scores(X)
        assert len(scores) == len(sample_df)

    def test_anomaly_scores_outliers_higher(self, sample_df, feature_cols):
        det = IsolationForestDetector(contamination=0.05, random_state=42)
        X = sample_df[feature_cols].values
        det.train(X)
        scores = det.anomaly_scores(X)
        mean_normal = scores[2:].mean()
        # Injected outliers should have above-average scores
        assert scores[0] > mean_normal
        assert scores[1] > mean_normal

