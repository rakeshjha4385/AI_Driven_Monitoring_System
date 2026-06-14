from src.mlops.mlflow_tracking import MLflowTracker
from src.anomaly_detection.isolation_forest import (
    IsolationForestDetector
)


def run_anomaly_detection(df, tracker: MLflowTracker = None):
    """
    Train an IsolationForest, label each row, and log everything to
    MLflow.

    Parameters
    ----------
    df      : DataFrame that includes feature columns
    tracker : optional parent MLflowTracker; if supplied a nested run
              is created so this step appears as a child in the pipeline
              run hierarchy

    Returns
    -------
    df with a new 'anomaly' column  (-1 = anomaly, 1 = normal)
    """

    features = df[["sales", "inventory", "price"]]

    detector = IsolationForestDetector()

    # ---- Determine whether to open a new top-level or nested run ----
    own_tracker = tracker is None
    if own_tracker:
        tracker = MLflowTracker(
            tracking_uri="http://localhost:5000",
            experiment_name="anomaly_detection"
        )
        tracker.start_run("anomaly_detection_run")
    else:
        tracker.start_run("anomaly_detection_run", nested=True)

    # ---- Train -------------------------------------------------------
    detector.train(features)

    # ---- Log hyper-parameters ----------------------------------------
    tracker.log_params(detector.get_params())

    # ---- Predict & compute metrics -----------------------------------
    predictions = detector.predict(features)
    df["anomaly"] = predictions

    anomaly_count = int((predictions == -1).sum())
    total_records = len(df)
    anomaly_scores = detector.anomaly_scores(features)

    tracker.log_metrics({
        "anomaly_total_records": total_records,
        "anomaly_count": anomaly_count,
        "anomaly_percentage": round(anomaly_count / total_records, 4),
        "anomaly_score_mean": round(float(anomaly_scores.mean()), 4),
        "anomaly_score_max": round(float(anomaly_scores.max()), 4)
    })

    # ---- Log model ---------------------------------------------------
    detector.log_to_mlflow(artifact_path="isolation_forest")

    # ---- Tags --------------------------------------------------------
    tracker.set_tags({
        "pipeline_stage": "anomaly_detection",
        "model_type": "IsolationForest"
    })

    if own_tracker:
        tracker.end_run()

    return df