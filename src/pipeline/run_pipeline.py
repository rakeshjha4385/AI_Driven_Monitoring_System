import os
import pandas as pd
from dotenv import load_dotenv

from src.mlops.mlflow_tracking import MLflowTracker
from src.ingestion.batch_loader import load_data

from src.preprocessing.validation import validate_data
from src.preprocessing.feature_engineering import engineer_features

from src.drift_detection.run_drift_detection import run_drift_detection
from src.drift_detection.category_drift import (
    category_level_drift, save_category_drift
)

from src.anomaly_detection.run_anomaly_detection import run_anomaly_detection

from src.monitoring.metrics import calculate_metrics
from src.monitoring.alerts import check_and_raise_alerts
from src.monitoring.health_check import run_health_check

from src.utils.logger import get_logger

logger = get_logger(__name__)

# Load the environment-specific .env file (ENV=dev|qa|prod)
_ENV = os.getenv("ENV", "dev")
load_dotenv(f".env.{_ENV}", override=False)

TRACKING_URI = os.getenv("MLFLOW_TRACKING_URI", "sqlite:///mlflow.db")
EXPERIMENT_NAME = "AI_Monitoring_System"
CLOUD_PROVIDER = os.getenv("CLOUD_PROVIDER", "local")


def run_pipeline():
    """
    End-to-end AI-driven monitoring pipeline.

    MLflow run hierarchy
    --------------------
    pipeline_run  (parent)
    ├── drift_detection_run      (nested child)
    ├── anomaly_detection_run    (nested child)
    └── monitoring_metrics_run   (nested child)
    """

    logger.info("Starting monitoring pipeline")

    # ------------------------------------------------------------------
    # Parent MLflow run
    # ------------------------------------------------------------------
    tracker = MLflowTracker(
        tracking_uri=TRACKING_URI,
        experiment_name=EXPERIMENT_NAME
    )
    tracker.start_run(
        run_name="pipeline_run",
        tags={
            "pipeline_stage": "full_pipeline",
            "environment": _ENV,
            "cloud_provider": CLOUD_PROVIDER
        }
    )

    tracker.log_params({
        "algorithm": "IsolationForest",
        "contamination": 0.05,
        "dataset": "EnterpriseMonitoring",
        "environment": _ENV,
        "cloud_provider": CLOUD_PROVIDER
    })

    # Run a health check and log results inside the parent run
    run_health_check(tracking_uri=TRACKING_URI)

    # ------------------------------------------------------------------
    # Load datasets from bronze layer (path from env / config)
    # ------------------------------------------------------------------
    reference_path = os.getenv(
        "REFERENCE_DATA_PATH", "data/raw/reference_data.csv"
    )
    current_path = os.getenv(
        "CURRENT_DATA_PATH", "data/raw/current_data.csv"
    )
    logger.info(f"Bronze layer provider : {CLOUD_PROVIDER}")
    logger.info(f"Reference data path   : {reference_path}")
    logger.info(f"Current data path     : {current_path}")

    reference_df = load_data(reference_path)
    current_df = load_data(current_path)

    logger.info(f"Reference records: {len(reference_df)}")
    logger.info(f"Current records:   {len(current_df)}")

    tracker.log_metrics({
        "input_reference_rows": len(reference_df),
        "input_current_rows": len(current_df)
    })

    # ------------------------------------------------------------------
    # Data validation (nested run)
    # ------------------------------------------------------------------
    tracker.start_run("data_validation_run", nested=True)

    validate_data(reference_df, context="reference")
    validate_data(current_df, context="current")

    tracker.end_run()   # close nested validation run
    logger.info("Data validation completed")

    # ------------------------------------------------------------------
    # Feature engineering (logged inside parent run)
    # ------------------------------------------------------------------
    current_df = engineer_features(current_df)
    reference_df = engineer_features(reference_df)
    logger.info("Feature engineering completed")

    # ------------------------------------------------------------------
    # Drift detection (nested run created inside run_drift_detection)
    # ------------------------------------------------------------------
    logger.info("Running drift detection")

    drift_report = run_drift_detection(
        reference_df,
        current_df,
        tracker=tracker
    )

    # Category-level drift (additional nested run)
    tracker.start_run("category_drift_run", nested=True)

    category_drift_df = category_level_drift(reference_df, current_df)
    highest_drift = float(category_drift_df["psi"].max())

    tracker.log_metrics({
        "highest_category_psi": round(highest_drift, 4),
        "category_drift_rows": len(category_drift_df)
    })

    save_category_drift(
        category_drift_df,
        "data/processed/category_drift.csv"
    )
    tracker.log_artifact(
        "data/processed/category_drift.csv",
        artifact_path="drift_reports"
    )

    tracker.end_run()   # close category_drift_run
    logger.info("Drift detection completed")

    # ------------------------------------------------------------------
    # Anomaly detection (nested run created inside run_anomaly_detection)
    # ------------------------------------------------------------------
    logger.info("Running anomaly detection")

    current_df = run_anomaly_detection(
        current_df,
        tracker=tracker
    )

    logger.info("Anomaly detection completed")

    # ------------------------------------------------------------------
    # Monitoring metrics + alerts (nested run)
    # ------------------------------------------------------------------
    tracker.start_run("monitoring_metrics_run", nested=True)

    metrics = calculate_metrics(current_df)
    logger.info(metrics)

    tracker.log_metrics({
        "monitor_total_records": metrics["total_records"],
        "monitor_anomaly_count": metrics["anomaly_count"],
        "monitor_anomaly_percentage": round(
            metrics["anomaly_percentage"], 4
        )
    })

    # Build a combined metrics dict for alert evaluation
    alert_metrics = {
        "anomaly_percentage": metrics["anomaly_percentage"],
        **{
            f"psi_{row['feature']}": row["psi"]
            for _, row in drift_report.iterrows()
        },
        **{
            f"p_value_{row['feature']}": row["p_value"]
            for _, row in drift_report.iterrows()
        }
    }
    alerts = check_and_raise_alerts(
        alert_metrics,
        tracking_uri=TRACKING_URI,
        run_id=tracker.get_run_id()
    )

    tracker.log_metric("alert_count", len(alerts))

    tracker.end_run()   # close monitoring_metrics_run

    # ------------------------------------------------------------------
    # Save pipeline output
    # ------------------------------------------------------------------
    output_path = "data/processed/anomaly_output.csv"
    current_df.to_csv(output_path, index=False)
    tracker.log_artifact(output_path, artifact_path="pipeline_outputs")

    tracker.log_metric("pipeline_status", 1)   # 1 = success
    logger.info("Pipeline completed successfully")

    # ------------------------------------------------------------------
    # Close parent run
    # ------------------------------------------------------------------
    tracker.end_run()

    return {
        "drift_report": drift_report,
        "metrics": metrics,
        "output_df": current_df,
        "alerts": alerts
    }