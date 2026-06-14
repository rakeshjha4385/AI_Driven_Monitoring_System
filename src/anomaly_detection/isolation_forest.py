import mlflow
import mlflow.sklearn
from mlflow.models.signature import infer_signature
from sklearn.ensemble import IsolationForest


class IsolationForestDetector:

    # Default hyper-parameters exposed as class attributes so the
    # pipeline runner can read them for MLflow param logging.
    CONTAMINATION = 0.05
    N_ESTIMATORS = 100
    RANDOM_STATE = 42

    def __init__(
            self,
            contamination: float = CONTAMINATION,
            n_estimators: int = N_ESTIMATORS,
            random_state: int = RANDOM_STATE
    ):
        self.contamination = contamination
        self.n_estimators = n_estimators
        self.random_state = random_state

        self.model = IsolationForest(
            contamination=contamination,
            n_estimators=n_estimators,
            random_state=random_state
        )
        self._signature = None

    def get_params(self) -> dict:
        """Return hyper-parameters suitable for mlflow.log_params."""
        return {
            "if_contamination": self.contamination,
            "if_n_estimators": self.n_estimators,
            "if_random_state": self.random_state
        }

    def train(self, X):
        self.model.fit(X)
        predictions = self.model.predict(X)
        self._signature = infer_signature(X, predictions)

    def predict(self, X):
        return self.model.predict(X)

    def anomaly_scores(self, X):
        """Return raw anomaly scores (higher = more anomalous)."""
        return -self.model.score_samples(X)

    def log_to_mlflow(self, artifact_path: str = "isolation_forest"):
        """
        Log hyper-parameters, the fitted model, and its signature to
        whatever MLflow run is currently active.
        """
        mlflow.log_params(self.get_params())
        mlflow.sklearn.log_model(
            self.model,
            artifact_path,
            signature=self._signature
        )

    def get_model(self):
        return self.model