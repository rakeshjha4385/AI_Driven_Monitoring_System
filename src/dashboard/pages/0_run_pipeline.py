import os
import time
import streamlit as st
from dotenv import load_dotenv

_ENV = os.getenv("ENV", "dev")
load_dotenv(f".env.{_ENV}", override=False)

from src.dashboard.components.sidebar import render_sidebar  # noqa: E402

st.set_page_config(page_title="Run Pipeline", page_icon="⚙️", layout="wide")
render_sidebar()

st.title("⚙️ Run Monitoring Pipeline")
st.caption(
    f"Environment: **{os.getenv('ENV','dev').upper()}**  |  "
    f"Cloud Provider: **{os.getenv('CLOUD_PROVIDER','local').upper()}**"
)
st.divider()

# ---- Pipeline steps visual -----------------------------------------------
st.subheader("Pipeline Steps")

steps = [
    ("1", "Data Validation",       "Validate schema & quality of bronze-layer data"),
    ("2", "Feature Engineering",   "Lag features, rolling mean, interaction terms"),
    ("3", "Drift Detection",       "PSI + KS-test across all monitored features"),
    ("4", "Category Drift",        "Per-category PSI analysis"),
    ("5", "Anomaly Detection",     "Isolation Forest — flag anomalous records"),
    ("6", "Monitoring Metrics",    "Compute KPIs and trigger stakeholder alerts"),
]

cols = st.columns(len(steps))
for col, (num, name, desc) in zip(cols, steps):
    with col:
        st.markdown(
            f"<div style='text-align:center;padding:8px;border:1px solid #ddd;"
            f"border-radius:8px;'>"
            f"<b style='font-size:1.4em;'>Step {num}</b><br/>"
            f"<b>{name}</b><br/>"
            f"<small>{desc}</small></div>",
            unsafe_allow_html=True
        )

st.divider()

# ---- Run button ----------------------------------------------------------
if st.button("▶  Run Full Pipeline", type="primary"):

    progress_bar = st.progress(0, text="Starting pipeline …")
    status_area = st.empty()
    log_area = st.expander("Live Logs", expanded=True)

    from src.pipeline.run_pipeline import run_pipeline  # lazy import

    log_lines = []

    def update_progress(step: int, total: int, message: str):
        progress_bar.progress(step / total, text=message)
        log_lines.append(f"✅  {message}")
        with log_area:
            st.code("\n".join(log_lines))

    try:
        update_progress(1, 7, "Step 1/6 — Data validation …")
        time.sleep(0.3)
        update_progress(2, 7, "Step 2/6 — Feature engineering …")
        time.sleep(0.3)
        update_progress(3, 7, "Step 3/6 — Drift detection …")

        result = run_pipeline()

        update_progress(7, 7, "Pipeline completed successfully ✅")
        progress_bar.progress(1.0, text="Done!")

        # ---- Summary cards ------------------------------------------
        st.divider()
        st.subheader("Run Summary")

        drift_df = result["drift_report"]
        metrics = result["metrics"]
        alerts = result.get("alerts", [])

        col1, col2, col3, col4 = st.columns(4)
        col1.metric("Total Records",     f"{metrics['total_records']:,}")
        col2.metric("Anomalies Detected", f"{int(metrics['anomaly_count']):,}")
        col3.metric("Anomaly Rate",       f"{metrics['anomaly_percentage']:.2%}")
        col4.metric("Alerts Triggered",   len(alerts),
                    delta_color="inverse" if alerts else "normal")

        st.divider()

        col_drift, col_alerts = st.columns(2)

        with col_drift:
            st.subheader("Drift Report")
            st.dataframe(drift_df, use_container_width=True)

        with col_alerts:
            st.subheader("Triggered Alerts")
            if alerts:
                for alert in alerts:
                    st.error(alert)
            else:
                st.success("No alerts triggered.")

        mlflow_uri = os.getenv("MLFLOW_TRACKING_URI", "http://localhost:5000")
        st.info(
            f"Full run details logged to MLflow → "
            f"[Open MLflow UI]({mlflow_uri})"
        )

    except Exception as exc:
        progress_bar.empty()
        st.error(f"Pipeline failed: {exc}")
        raise
