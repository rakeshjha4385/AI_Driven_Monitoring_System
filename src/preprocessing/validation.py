import pandas as pd
import mlflow


REQUIRED_COLUMNS = ["sales", "inventory", "price", "category_id"]


def validate_data(df: pd.DataFrame, context: str = "current") -> dict:
    """
    Run basic schema and quality checks on a DataFrame, log the results
    to the currently active MLflow run, and return a validation report.

    Parameters
    ----------
    df      : the DataFrame to validate
    context : label used in metric keys ("reference" / "current")

    Returns
    -------
    report dict with keys: passed, missing_columns, null_counts,
                            negative_sales_count, negative_price_count
    """
    report = {
        "passed": True,
        "missing_columns": [],
        "null_counts": {},
        "negative_sales_count": 0,
        "negative_price_count": 0
    }

    # --- Schema check -----------------------------------------------
    for col in REQUIRED_COLUMNS:
        if col not in df.columns:
            report["missing_columns"].append(col)
            report["passed"] = False

    # --- Null check --------------------------------------------------
    null_counts = df.isnull().sum()
    report["null_counts"] = null_counts.to_dict()
    if null_counts.sum() > 0:
        report["passed"] = False

    # --- Domain checks -----------------------------------------------
    if "sales" in df.columns:
        neg_sales = int((df["sales"] < 0).sum())
        report["negative_sales_count"] = neg_sales
        if neg_sales > 0:
            report["passed"] = False

    if "price" in df.columns:
        neg_price = int((df["price"] < 0).sum())
        report["negative_price_count"] = neg_price
        if neg_price > 0:
            report["passed"] = False

    # --- MLflow logging ----------------------------------------------
    _log_validation(report, context, df)

    return report


def _log_validation(report: dict, context: str, df: pd.DataFrame):
    """Log validation results to the active MLflow run."""
    try:
        prefix = f"validate_{context}"
        mlflow.log_metrics({
            f"{prefix}_total_nulls": sum(report["null_counts"].values()),
            f"{prefix}_negative_sales": report["negative_sales_count"],
            f"{prefix}_negative_price": report["negative_price_count"],
            f"{prefix}_missing_columns": len(report["missing_columns"]),
            f"{prefix}_row_count": len(df)
        })
        mlflow.set_tag(
            f"{prefix}_passed",
            str(report["passed"])
        )
    except Exception:
        pass  # Non-fatal if no active run
