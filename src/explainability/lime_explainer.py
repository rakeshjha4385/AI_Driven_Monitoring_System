import numpy as np
import mlflow

try:
    import lime
    import lime.lime_tabular
    LIME_AVAILABLE = True
except ImportError:
    LIME_AVAILABLE = False


class LimeExplainer:
    """
    LIME tabular explainer wrapper.
    Explains individual predictions and logs per-feature importance
    values + the HTML explanation report to the currently active
    MLflow run.
    """

    def __init__(
            self,
            training_data,
            feature_names: list,
            mode: str = "classification",
            discretize_continuous: bool = True
    ):
        if not LIME_AVAILABLE:
            raise ImportError(
                "LIME is required. Install it with: pip install lime"
            )

        self.feature_names = feature_names
        self.mode = mode
        self.explainer = lime.lime_tabular.LimeTabularExplainer(
            training_data=np.array(training_data),
            feature_names=feature_names,
            mode=mode,
            discretize_continuous=discretize_continuous
        )

    # ------------------------------------------------------------------
    # Explanation
    # ------------------------------------------------------------------

    def explain_instance(
            self,
            instance,
            predict_fn,
            num_features: int = None
    ):
        """
        Explain a single instance.

        Parameters
        ----------
        instance    : 1-D array-like, the sample to explain
        predict_fn  : callable, model.predict_proba or model.predict
        num_features: number of top features to include (default = all)

        Returns
        -------
        lime Explanation object
        """
        if num_features is None:
            num_features = len(self.feature_names)

        explanation = self.explainer.explain_instance(
            data_row=np.array(instance),
            predict_fn=predict_fn,
            num_features=num_features
        )
        return explanation

    # ------------------------------------------------------------------
    # MLflow logging
    # ------------------------------------------------------------------

    def log_explanation_to_mlflow(
            self,
            explanation,
            instance_index: int = 0,
            artifact_path: str = "lime",
            html_tmp_path: str = "/tmp/lime_explanation.html"
    ):
        """
        Log per-feature LIME weights as MLflow metrics and save the
        HTML explanation report as an artifact.

        Parameters
        ----------
        explanation    : LIME Explanation object returned by explain_instance
        instance_index : used as the step value so multiple instances can
                         be logged in a single run
        artifact_path  : sub-folder in the MLflow artifact store
        html_tmp_path  : temporary path for the HTML report
        """
        # Feature importance weights
        for feature, weight in explanation.as_list():
            safe_key = feature.replace(" ", "_").replace(">", "gt").replace("<", "lt")
            mlflow.log_metric(
                f"lime_{safe_key}",
                round(float(weight), 6),
                step=instance_index
            )

        # Save + upload HTML explanation
        try:
            explanation.save_to_file(html_tmp_path)
            mlflow.log_artifact(html_tmp_path, artifact_path=artifact_path)
        except Exception:
            pass  # Non-fatal

    def log_aggregate_importance(
            self,
            instances,
            predict_fn,
            num_features: int = None,
            artifact_path: str = "lime"
    ):
        """
        Explain every instance in *instances*, average the absolute
        feature weights, and log summary metrics to MLflow.
        """
        if num_features is None:
            num_features = len(self.feature_names)

        agg = {f: 0.0 for f in self.feature_names}
        count = 0

        for instance in instances:
            exp = self.explain_instance(instance, predict_fn, num_features)
            for feature, weight in exp.as_list():
                # LIME feature labels may include bin ranges; use partial match
                for fname in self.feature_names:
                    if fname in feature:
                        agg[fname] += abs(weight)
                        break
            count += 1

        if count > 0:
            metrics = {
                f"lime_avg_{f}": round(agg[f] / count, 6)
                for f in self.feature_names
            }
            mlflow.log_metrics(metrics)
            mlflow.set_tag("lime_instances_explained", str(count))
