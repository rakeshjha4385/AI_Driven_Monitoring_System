"""
Unit tests — Drift Detection
"""
import numpy as np
import pandas as pd
import pytest
from src.drift_detection.psi import calculate_psi
from src.drift_detection.ks_test import calculate_ks


@pytest.fixture
def stable_data():
    rng = np.random.default_rng(0)
    ref = pd.Series(rng.normal(100, 10, 1000))
    cur = pd.Series(rng.normal(100, 10, 1000))   # same distribution
    return ref, cur


@pytest.fixture
def drifted_data():
    rng = np.random.default_rng(1)
    ref = pd.Series(rng.normal(100, 10, 1000))
    cur = pd.Series(rng.normal(200, 30, 1000))   # strongly shifted
    return ref, cur


class TestPSI:
    def test_psi_stable_is_low(self, stable_data):
        ref, cur = stable_data
        psi = calculate_psi(ref, cur)
        assert psi < 0.10, f"Expected PSI < 0.10 for stable data, got {psi:.4f}"

    def test_psi_drifted_is_high(self, drifted_data):
        ref, cur = drifted_data
        psi = calculate_psi(ref, cur)
        assert psi > 0.25, f"Expected PSI > 0.25 for drifted data, got {psi:.4f}"

    def test_psi_returns_float(self, stable_data):
        ref, cur = stable_data
        result = calculate_psi(ref, cur)
        assert isinstance(result, float)

    def test_psi_non_negative(self, stable_data):
        ref, cur = stable_data
        assert calculate_psi(ref, cur) >= 0


class TestKSTest:
    def test_ks_stable_high_pvalue(self, stable_data):
        ref, cur = stable_data
        result = calculate_ks(ref, cur)
        assert result["p_value"] > 0.05, \
            f"Expected p > 0.05 for stable data, got {result['p_value']}"

    def test_ks_drifted_low_pvalue(self, drifted_data):
        ref, cur = drifted_data
        result = calculate_ks(ref, cur)
        assert result["p_value"] < 0.05, \
            f"Expected p < 0.05 for drifted data, got {result['p_value']}"

    def test_ks_returns_dict_with_keys(self, stable_data):
        ref, cur = stable_data
        result = calculate_ks(ref, cur)
        assert "ks_statistic" in result
        assert "p_value" in result

    def test_ks_statistic_between_0_and_1(self, stable_data):
        ref, cur = stable_data
        result = calculate_ks(ref, cur)
        assert 0.0 <= result["ks_statistic"] <= 1.0

