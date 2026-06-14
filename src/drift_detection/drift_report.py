import os
import pandas as pd


class DriftReport:

    @staticmethod
    def classify_drift(psi_score: float) -> str:
        """
        Industry-standard PSI interpretation.

        PSI < 0.10  -> No Drift
        PSI < 0.25  -> Moderate Drift
        PSI >= 0.25 -> Significant Drift
        """

        if psi_score < 0.10:
            return "No Drift"

        if psi_score < 0.25:
            return "Moderate Drift"

        return "Significant Drift"

    @classmethod
    def generate_report(cls, drift_results):

        report_df = pd.DataFrame(drift_results)

        report_df["drift_status"] = report_df["psi"].apply(
            cls.classify_drift
        )

        return report_df

    @staticmethod
    def generate_summary(report_df):

        total_features = len(report_df)

        no_drift = len(
            report_df[
                report_df["drift_status"] == "No Drift"
            ]
        )

        moderate_drift = len(
            report_df[
                report_df["drift_status"] == "Moderate Drift"
            ]
        )

        significant_drift = len(
            report_df[
                report_df["drift_status"] == "Significant Drift"
            ]
        )

        summary = {
            "total_features": total_features,
            "no_drift_features": no_drift,
            "moderate_drift_features": moderate_drift,
            "significant_drift_features": significant_drift
        }

        return summary

    @staticmethod
    def save_report(
        report_df,
        output_path="data/processed/drift_report.csv"
    ):

        os.makedirs(
            os.path.dirname(output_path),
            exist_ok=True
        )

        report_df.to_csv(
            output_path,
            index=False
        )

        print(
            f"Drift report saved to: {output_path}"
        )

    @staticmethod
    def print_summary(summary):

        print("\n" + "=" * 60)
        print("DRIFT SUMMARY")
        print("=" * 60)

        print(
            f"Total Features           : {summary['total_features']}"
        )

        print(
            f"No Drift Features        : {summary['no_drift_features']}"
        )

        print(
            f"Moderate Drift Features  : {summary['moderate_drift_features']}"
        )

        print(
            f"Significant Drift Features : {summary['significant_drift_features']}"
        )

        print("=" * 60)