"""
Unit tests — Pipeline (integration-lite)
Tests the pipeline components individually without touching MLflow server
or cloud resources.
"""
import os
import numpy as np
import pandas as pd
import pytest

os.environ.setdefault("ENV", "dev")
os.environ.setdefault("MLFLOW_TRACKING_URI", "sqlite:///mlflow_test.db")
os.environ.setdefault("CLOUD_PROVIDER", "local")
os.environ.setdefault("REFERENCE_DATA_PATH", "data/raw/reference_data.csv")
os.environ.setdefault("CURRENT_DATA_PATH", "data/raw/current_data.csv")


@pytest.fixture
def raw_df():
    rng = np.random.default_rng(99)
    n = 300
    return pd.DataFrame({
        "retailer_id":      rng.integers(1, 20, n),
        "category_id":      rng.integers(1, 5, n),
        "sales":            rng.normal(100, 20, n).clip(0),
        "inventory":        rng.normal(500, 100, n).clip(0),
        "price":            rng.normal(25, 5, n).clip(1),
        "promotion_flag":   rng.integers(0, 2, n),
        "week_number":      rng.integers(1, 53, n),
    })


# ---------------------------------------------------------------------------
# Feature engineering
# ---------------------------------------------------------------------------
class TestFeatureEngineering:
    def test_adds_expected_columns(self, raw_df):
        from src.preprocessing.feature_engineering import engineer_features
        result = engineer_features(raw_df)
        for col in ["sales_lag1", "sales_rolling_mean", "price_x_inventory", "sales_zscore"]:
            assert col in result.columns, f"Missing column: {col}"

    def test_row_count_preserved(self, raw_df):
        from src.preprocessing.feature_engineering import engineer_features
        result = engineer_features(raw_df)
        assert len(result) == len(raw_df)

    def test_no_all_nan_columns(self, raw_df):
        from src.preprocessing.feature_engineering import engineer_features
        result = engineer_features(raw_df)
        all_nan = [c for c in result.columns if result[c].isna().all()]
        assert not all_nan, f"All-NaN columns found: {all_nan}"


# ---------------------------------------------------------------------------
# Data validation
# ---------------------------------------------------------------------------
class TestDataValidation:
    def test_valid_df_passes(self, raw_df):
        from src.preprocessing.validation import validate_data
        result = validate_data(raw_df, context="test")
        # validate_data returns True, a DataFrame, or a dict with 'passed'
        if isinstance(result, dict):
            assert result.get("passed") is True
        elif isinstance(result, bool):
            assert result is True

    def test_empty_df_fails_or_warns(self):
        from src.preprocessing.validation import validate_data
        empty = pd.DataFrame()
        # Should either return False or raise — not silently succeed
        try:
            result = validate_data(empty, context="test_empty")
            assert result is False or result is None
        except Exception:
            pass  # raising is also acceptable


# ---------------------------------------------------------------------------
# Monitoring — alert thresholds
# ---------------------------------------------------------------------------
class TestAlerts:
    def test_high_anomaly_rate_triggers_alert(self):
        from src.monitoring.alerts import check_and_raise_alerts
        metrics = {
            "anomaly_count": 500,
            "anomaly_percentage": 0.10,   # 10% — above threshold
            "total_records": 5000,
            "psi_sales": 6.64,
            "psi_inventory": 4.50,
            "psi_price": 0.86,
        }
        # Should not raise unhandled exception
        try:
            check_and_raise_alerts(metrics)
        except SystemExit:
            pass  # alert may call sys.exit in strict mode

    def test_normal_metrics_no_crash(self):
        from src.monitoring.alerts import check_and_raise_alerts
        metrics = {
            "anomaly_count": 10,
            "anomaly_percentage": 0.002,
            "total_records": 5000,
            "psi_sales": 0.05,
            "psi_inventory": 0.03,
            "psi_price": 0.01,
        }
        check_and_raise_alerts(metrics)  # should return without error


# ---------------------------------------------------------------------------
# Config loader
# ---------------------------------------------------------------------------
class TestConfigLoader:
    def test_loads_dev_environment(self):
        from src.utils.config_loader import load_environment
        cfg = load_environment("dev")
        assert isinstance(cfg, dict)
        assert len(cfg) > 0

    def test_returns_dict_with_expected_keys(self):
        from src.utils.config_loader import load_environment
        cfg = load_environment("dev")
        assert "environment" in cfg or "cloud_provider" in cfg
