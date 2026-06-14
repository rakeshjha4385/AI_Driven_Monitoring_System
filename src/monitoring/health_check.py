import mlflow
from datetime import datetime


def run_health_check(
        tracking_uri: str = "http://localhost:5000"
) -> dict:
    """
    Verify the MLflow tracking server is reachable and log system-level
    health metrics to an MLflow run.

    Returns
    -------
    dict with keys: mlflow_reachable (bool), latency_ms (float or None)
    """
    import time
    import requests

    result = {"mlflow_reachable": False, "latency_ms": None}

    start = time.time()
    try:
        response = requests.get(
            tracking_uri.rstrip("/") + "/health",
            timeout=5
        )
        latency_ms = round((time.time() - start) * 1000, 2)
        result["mlflow_reachable"] = response.status_code == 200
        result["latency_ms"] = latency_ms
    except Exception as exc:
        result["error"] = str(exc)

    # Log results to whatever run is currently active
    _log_health_check(result)

    return result


def _log_health_check(result: dict):
    """Log health check results as MLflow metrics/tags."""
    try:
        mlflow.set_tag("health_check_timestamp", datetime.utcnow().isoformat())
        mlflow.set_tag(
            "mlflow_server_reachable",
            str(result["mlflow_reachable"])
        )
        if result.get("latency_ms") is not None:
            mlflow.log_metric(
                "mlflow_server_latency_ms",
                result["latency_ms"]
            )
    except Exception:
        pass  # Non-fatal if no active run
