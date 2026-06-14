import pandas as pd
import numpy as np
import mlflow


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Apply feature engineering transformations and log a summary of the
    resulting features to the currently active MLflow run.

    Transformations applied
    -----------------------
    * sales_lag1          : previous period sales (shift by 1)
    * sales_rolling_mean  : 3-period rolling mean of sales
    * price_x_inventory   : interaction term
    * sales_zscore        : z-score normalised sales

    Returns
    -------
    df with additional engineered columns
    """
    df = df.copy()

    # Lag feature
    df["sales_lag1"] = df["sales"].shift(1).fillna(0)

    # Rolling statistics
    df["sales_rolling_mean"] = (
        df["sales"].rolling(window=3, min_periods=1).mean()
    )

    # Interaction term
    df["price_x_inventory"] = df["price"] * df["inventory"]

    # Z-score normalisation
    sales_mean = df["sales"].mean()
    sales_std = df["sales"].std()
    df["sales_zscore"] = (
        (df["sales"] - sales_mean) / sales_std
        if sales_std > 0 else 0.0
    )

    # ---- MLflow logging -------------------------------------------
    _log_feature_engineering(df, sales_mean, sales_std)

    return df


def _log_feature_engineering(df, sales_mean, sales_std):
    """Log feature engineering statistics to the active MLflow run."""
    try:
        mlflow.log_params({
            "fe_sales_mean": round(float(sales_mean), 4),
            "fe_sales_std": round(float(sales_std), 4),
            "fe_new_features": "sales_lag1,sales_rolling_mean,"
                               "price_x_inventory,sales_zscore"
        })
        mlflow.log_metrics({
            "fe_output_rows": len(df),
            "fe_output_columns": len(df.columns)
        })
        mlflow.set_tag("feature_engineering_applied", "true")
    except Exception:
        pass  # Non-fatal if no active run
