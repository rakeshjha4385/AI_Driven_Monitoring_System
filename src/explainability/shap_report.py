import pandas as pd
import mlflow


def generate_shap_summary(
        shap_values,
        columns
) -> pd.DataFrame:
    """
    Build a per-feature importance DataFrame from SHAP values and
    log it as an MLflow artifact (CSV) in the currently active run.
    """
    importance = abs(shap_values.values).mean(axis=0)

    summary_df = pd.DataFrame({
        "feature": columns,
        "importance": importance
    }).sort_values("importance", ascending=False)

    # ---- MLflow artifact logging -----------------------------------
    _log_shap_summary_artifact(summary_df)

    return summary_df


def _log_shap_summary_artifact(
        summary_df: pd.DataFrame,
        tmp_path: str = "/tmp/shap_feature_importance.csv"
):
    """Save the summary DataFrame to a temp CSV and upload to MLflow."""
    try:
        summary_df.to_csv(tmp_path, index=False)
        mlflow.log_artifact(tmp_path, artifact_path="shap")
    except Exception:
        pass  # Non-fatal if no active run