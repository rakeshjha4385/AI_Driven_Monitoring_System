import mlflow
import mlflow.sklearn
from sklearn.ensemble import IsolationForest
from mlflow.models.signature import infer_signature

from src.mlops.mlflow_tracking import MLflowTracker
from src.mlops.model_registry import ModelRegistry


def retrain_isolation_forest(
        X_train,
        contamination: float = 0.05,
        random_state: int = 42,
        tracking_uri: str = "http://localhost:5000",
        model_name: str = "isolation_forest_anomaly_detector",
        auto_promote: bool = False
):
    """
    Re-train an IsolationForest model, log everything to MLflow, and
    optionally register + promote the new version in the Model Registry.

    Parameters
    ----------
    X_train      : array-like of shape (n_samples, n_features)
    contamination: expected proportion of anomalies
    random_state : reproducibility seed
    tracking_uri : MLflow server URI
    model_name   : name under which the model is registered
    auto_promote : if True, move the new version straight to Production

    Returns
    -------
    dict with keys: run_id, model_version, model
    """

    tracker = MLflowTracker(
        tracking_uri=tracking_uri,
        experiment_name="retraining_pipeline"
    )
    tracker.start_run(
        run_name="retrain_isolation_forest",
        tags={"pipeline_stage": "retraining", "model_type": "IsolationForest"}
    )

    # ---- Train -------------------------------------------------------
    params = {
        "contamination": contamination,
        "random_state": random_state,
        "n_estimators": 100,
        "max_samples": "auto"
    }
    tracker.log_params(params)

    model = IsolationForest(**params)
    model.fit(X_train)

    # ---- Evaluate (basic) --------------------------------------------
    scores = -model.score_samples(X_train)
    anomaly_labels = model.predict(X_train)
    detected_anomalies = (anomaly_labels == -1).sum()

    tracker.log_metrics({
        "training_samples": len(X_train),
        "detected_anomalies": int(detected_anomalies),
        "anomaly_rate": round(detected_anomalies / len(X_train), 4)
    })

    # ---- Log model with signature ------------------------------------
    signature = infer_signature(X_train, anomaly_labels)
    tracker.log_sklearn_model(
        model,
        artifact_path="isolation_forest",
        signature=signature
    )

    run_id = tracker.get_run_id()
    tracker.end_run()

    print(f"Retraining completed — run_id: {run_id}")

    # ---- Register (optional) ----------------------------------------
    model_version = None
    registry = ModelRegistry(tracking_uri=tracking_uri)

    model_version = registry.register_model(
        run_id=run_id,
        artifact_path="isolation_forest",
        model_name=model_name
    )

    if auto_promote:
        registry.transition_to_staging(model_name, model_version)
        registry.transition_to_production(model_name, model_version)

    return {
        "run_id": run_id,
        "model_version": model_version,
        "model": model
    }
