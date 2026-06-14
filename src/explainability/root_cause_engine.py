import mlflow
import pandas as pd


class RootCauseAnalyzer:

    @staticmethod
    def identify_root_cause(shap_df) -> dict:
        """
        Return the feature with the highest mean absolute SHAP importance
        and log it as MLflow metrics + tags in the currently active run.
        """
        top_feature = (
            shap_df
            .sort_values("importance", ascending=False)
            .iloc[0]
        )

        result = {
            "root_cause": top_feature["feature"],
            "importance": round(float(top_feature["importance"]), 4)
        }

        # ---- MLflow logging -----------------------------------------
        try:
            mlflow.log_metric("root_cause_importance", result["importance"])
            mlflow.set_tag("root_cause_feature", result["root_cause"])
        except Exception:
            pass  # Non-fatal if no active run

        return result