import mlflow

from src.mlops.mlflow_tracking import MLflowTracker
from src.drift_detection.drift_monitor import DriftMonitor
from src.drift_detection.drift_report import DriftReport


def run_drift_detection(
        reference_df,
        current_df,
        tracker: MLflowTracker = None
):
    """
    Compute PSI + KS drift for every monitored feature and log all
    results to MLflow.

    Parameters
    ----------
    reference_df : baseline DataFrame
    current_df   : current production DataFrame
    tracker      : optional parent MLflowTracker; a nested run is
                   created when provided

    Returns
    -------
    report_df : DataFrame with per-feature drift results
    """

    monitor = DriftMonitor()
    drift_results = []

    monitored_columns = ["sales", "inventory", "price"]

    for col in monitored_columns:
        result = monitor.evaluate_feature(
            reference_df[col],
            current_df[col],
            col
        )
        drift_results.append(result)

    report_df = DriftReport.generate_report(drift_results)
    summary = DriftReport.generate_summary(report_df)

    # ---- MLflow logging -------------------------------------------
    own_tracker = tracker is None
    if own_tracker:
        tracker = MLflowTracker(
            tracking_uri="http://localhost:5000",
            experiment_name="drift_detection"
        )
        tracker.start_run("drift_detection_run")
    else:
        tracker.start_run("drift_detection_run", nested=True)

    # Per-feature PSI and KS metrics
    flat_metrics = {}
    for result in drift_results:
        feat = result["feature"]
        flat_metrics[f"psi_{feat}"] = result["psi"]
        flat_metrics[f"ks_statistic_{feat}"] = result["ks_statistic"]
        flat_metrics[f"p_value_{feat}"] = result["p_value"]

    tracker.log_metrics(flat_metrics)

    # Summary-level metrics
    tracker.log_metrics({
        "drift_total_features": summary["total_features"],
        "drift_no_drift_count": summary["no_drift_features"],
        "drift_moderate_count": summary["moderate_drift_features"],
        "drift_significant_count": summary["significant_drift_features"]
    })

    # Tags
    tracker.set_tags({
        "pipeline_stage": "drift_detection",
        "reference_records": str(len(reference_df)),
        "current_records": str(len(current_df))
    })

    # Save + upload drift report CSV as an MLflow artifact
    DriftReport.save_report(report_df)
    tracker.log_artifact(
        "data/processed/drift_report.csv",
        artifact_path="drift_reports"
    )

    DriftReport.print_summary(summary)

    if own_tracker:
        tracker.end_run()

    return report_df