import streamlit as st
import pandas as pd


def render_kpi_row(total: int, anomalies: int, anomaly_pct: float):
    """Render a single row of three KPI metric cards."""
    col1, col2, col3 = st.columns(3)
    col1.metric("Total Records", f"{total:,}")
    col2.metric(
        "Anomalies Detected",
        f"{anomalies:,}",
        delta=f"{anomaly_pct:.1%} of records",
        delta_color="inverse"
    )
    col3.metric(
        "Anomaly Rate",
        f"{anomaly_pct:.2%}",
        delta="threshold: 10%",
        delta_color="inverse" if anomaly_pct > 0.10 else "normal"
    )


def render_drift_kpi_row(report_df: pd.DataFrame):
    """Render KPI row summarising drift status across features."""
    total = len(report_df)
    no_drift = (report_df["drift_status"] == "No Drift").sum()
    moderate = (report_df["drift_status"] == "Moderate Drift").sum()
    significant = (report_df["drift_status"] == "Significant Drift").sum()

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Features Monitored", total)
    col2.metric("No Drift", no_drift, delta_color="normal")
    col3.metric("Moderate Drift", moderate, delta_color="off")
    col4.metric(
        "Significant Drift",
        significant,
        delta_color="inverse" if significant > 0 else "normal"
    )
