import mlflow
from datetime import datetime

from src.cloud.alert_dispatcher import AlertDispatcher


ALERT_THRESHOLDS = {
    "anomaly_percentage": 0.10,   # > 10 % anomalies
    "psi_significant": 0.25,      # PSI threshold for significant drift
    "p_value_drift": 0.05         # KS p-value below which drift is flagged
}


def check_and_raise_alerts(
        metrics: dict,
        tracking_uri: str = "http://localhost:5000",
        run_id: str = None
) -> list:
    """
    Evaluate *metrics* against thresholds, log to MLflow, dispatch
    notifications via the cloud-aware AlertDispatcher, and return the
    list of triggered alert messages.

    Parameters
    ----------
    metrics      : dict of metric_name -> float produced by the pipeline
    tracking_uri : MLflow server URI
    run_id       : MLflow run ID attached to outbound notifications

    Returns
    -------
    list of alert message strings
    """
    alerts = []

    # --- Anomaly rate alert ------------------------------------------
    if metrics.get("anomaly_percentage", 0) > ALERT_THRESHOLDS["anomaly_percentage"]:
        msg = (
            f"[ALERT] High anomaly rate: "
            f"{metrics['anomaly_percentage']:.2%} "
            f"(threshold: {ALERT_THRESHOLDS['anomaly_percentage']:.0%})"
        )
        alerts.append(msg)

    # --- PSI drift alert --------------------------------------------
    for key, val in metrics.items():
        if key.startswith("psi_") and val >= ALERT_THRESHOLDS["psi_significant"]:
            feature = key.replace("psi_", "")
            msg = (
                f"[ALERT] Significant drift detected on '{feature}': "
                f"PSI={val:.4f}"
            )
            alerts.append(msg)

    # --- KS p-value alert -------------------------------------------
    for key, val in metrics.items():
        if key.startswith("p_value_") and val < ALERT_THRESHOLDS["p_value_drift"]:
            feature = key.replace("p_value_", "")
            msg = (
                f"[ALERT] KS test flagged drift on '{feature}': "
                f"p-value={val:.4f}"
            )
            alerts.append(msg)

    # --- Log to MLflow -----------------------------------------------
    _log_alerts(alerts, metrics)

    # --- Print to console --------------------------------------------
    if alerts:
        print("\n" + "=" * 60)
        print("MONITORING ALERTS")
        print("=" * 60)
        for alert in alerts:
            print(alert)
        print("=" * 60 + "\n")
    else:
        print("No alerts triggered.")

    # --- Dispatch notifications to stakeholders ----------------------
    dispatcher = AlertDispatcher()
    dispatcher.dispatch(alerts, metrics=metrics, run_id=run_id)

    return alerts


def _log_alerts(alerts: list, metrics: dict):
    """Tag the active MLflow run with alert information."""
    try:
        mlflow.set_tag("alert_count", str(len(alerts)))
        mlflow.set_tag(
            "alerts_triggered",
            "true" if alerts else "false"
        )
        mlflow.set_tag(
            "alert_timestamp",
            datetime.utcnow().isoformat()
        )
        if alerts:
            # Log full alert messages (truncated to MLflow tag limit)
            for i, msg in enumerate(alerts):
                mlflow.set_tag(f"alert_{i}", msg[:500])
    except Exception:
        pass  # Non-fatal if no active run
