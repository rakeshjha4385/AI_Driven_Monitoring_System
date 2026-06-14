import mlflow
import mlflow.sklearn
import mlflow.keras
import mlflow.pytorch


class MLflowTracker:
    """
    Central MLflow tracking utility for the AI-Driven Monitoring System.
    Provides a thin wrapper around the MLflow API so all pipeline
    components share a consistent interface.
    """

    def __init__(
            self,
            tracking_uri: str = "http://localhost:5000",
            experiment_name: str = "AI_Monitoring_System"
    ):
        mlflow.set_tracking_uri(tracking_uri)
        mlflow.set_experiment(experiment_name)
        self.run = None

    # ------------------------------------------------------------------
    # Run lifecycle
    # ------------------------------------------------------------------

    def start_run(self, run_name: str, nested: bool = False, tags: dict = None):
        """Start (or nest) an MLflow run.  Returns self for chaining."""
        self.run = mlflow.start_run(
            run_name=run_name,
            nested=nested,
            tags=tags or {}
        )
        return self

    def end_run(self):
        """End the active MLflow run."""
        mlflow.end_run()

    def get_run_id(self) -> str:
        """Return the run-id of the currently active run."""
        return self.run.info.run_id if self.run else None

    # ------------------------------------------------------------------
    # Logging helpers
    # ------------------------------------------------------------------

    def log_params(self, params: dict):
        """Log a dictionary of hyper-parameters."""
        mlflow.log_params(params)

    def log_metric(self, key: str, value: float, step: int = None):
        """Log a single scalar metric."""
        mlflow.log_metric(key, value, step=step)

    def log_metrics(self, metrics: dict, step: int = None):
        """Log a dictionary of scalar metrics."""
        mlflow.log_metrics(metrics, step=step)

    def set_tags(self, tags: dict):
        """Attach arbitrary key-value tags to the active run."""
        mlflow.set_tags(tags)

    def log_artifact(self, local_path: str, artifact_path: str = None):
        """Upload a local file or directory as a run artifact."""
        mlflow.log_artifact(local_path, artifact_path=artifact_path)

    def log_artifacts(self, local_dir: str, artifact_path: str = None):
        """Upload all files in a local directory as run artifacts."""
        mlflow.log_artifacts(local_dir, artifact_path=artifact_path)

    # ------------------------------------------------------------------
    # Model logging
    # ------------------------------------------------------------------

    def log_sklearn_model(self, model, artifact_path: str, signature=None):
        """Log a scikit-learn model with optional input/output signature."""
        mlflow.sklearn.log_model(
            model,
            artifact_path,
            signature=signature
        )

    def log_keras_model(self, model, artifact_path: str):
        """Log a Keras/TF model."""
        mlflow.keras.log_model(model, artifact_path)

    def log_pytorch_model(self, model, artifact_path: str):
        """Log a PyTorch model."""
        mlflow.pytorch.log_model(model, artifact_path)

    # ------------------------------------------------------------------
    # Backward-compat alias kept for existing call-sites
    # ------------------------------------------------------------------

    def log_model(self, model, artifact_path: str):
        """Alias for log_sklearn_model (backward compatibility)."""
        self.log_sklearn_model(model, artifact_path)