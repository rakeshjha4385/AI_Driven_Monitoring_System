import pandas as pd


def load_drift_report():

    return pd.read_csv(
        "data/processed/drift_report.csv"
    )


def load_anomaly_report():

    return pd.read_csv(
        "data/processed/anomaly_output.csv"
    )