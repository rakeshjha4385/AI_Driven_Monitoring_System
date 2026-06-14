import shap
import pandas as pd
import mlflow


class ShapExplainer:

    def __init__(self, model):
        self.model = model
        self._shap_values = None

    def explain(self, X):
        """
        Compute SHAP values for X using the appropriate explainer type.
        Results are cached on the instance for later logging.
        """
        explainer = shap.Explainer(self.model)
        self._shap_values = explainer(X)
        return self._shap_values

    def log_to_mlflow(
            self,
            columns,
            artifact_path: str = "shap",
            tmp_plot_path: str = "/tmp/shap_summary.png"
    ):
        """
        Log mean absolute SHAP importances as MLflow metrics and upload
        the SHAP summary bar plot as an artifact.

        Parameters
        ----------
        columns        : feature column names (list or Index)
        artifact_path  : sub-folder inside the MLflow artifact store
        tmp_plot_path  : temporary file path for the saved plot image
        """
        if self._shap_values is None:
            raise RuntimeError(
                "Call explain() before log_to_mlflow()."
            )

        import numpy as np

        # Per-feature mean |SHAP|
        importances = abs(self._shap_values.values).mean(axis=0)
        importance_dict = {
            f"shap_{col}": round(float(val), 6)
            for col, val in zip(columns, importances)
        }
        mlflow.log_metrics(importance_dict)

        # Save SHAP bar plot and upload as artifact
        try:
            import matplotlib
            matplotlib.use("Agg")
            import matplotlib.pyplot as plt

            shap.plots.bar(self._shap_values, show=False)
            plt.tight_layout()
            plt.savefig(tmp_plot_path, bbox_inches="tight")
            plt.close()
            mlflow.log_artifact(tmp_plot_path, artifact_path=artifact_path)
        except Exception:
            # Non-fatal: matplotlib may not be available in all envs
            pass