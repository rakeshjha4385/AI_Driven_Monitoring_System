from src.drift_detection.psi import calculate_psi
from src.drift_detection.ks_test import calculate_ks


class DriftMonitor:

    def __init__(self):
        pass

    def evaluate_feature(
        self,
        reference,
        current,
        feature_name
    ):

        psi_score = calculate_psi(
            reference,
            current
        )

        ks_result = calculate_ks(
            reference,
            current
        )

        return {
            "feature": feature_name,
            "psi": psi_score,
            "ks_statistic": ks_result["ks_statistic"],
            "p_value": ks_result["p_value"]
        }