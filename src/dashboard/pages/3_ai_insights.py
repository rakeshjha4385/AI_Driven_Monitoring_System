import os
import streamlit as st
import pandas as pd
from dotenv import load_dotenv

_ENV = os.getenv("ENV", "dev")
load_dotenv(f".env.{_ENV}", override=False)

from src.dashboard.components.sidebar import render_sidebar  # noqa: E402

st.set_page_config(
    page_title="AI Insights", page_icon="💡", layout="wide"
)
render_sidebar()

st.title("💡 AI-Generated Insights")
st.caption(
    "Automated root-cause analysis and plain-English explanations "
    "of detected drift and anomalies."
)
st.divider()

DRIFT_PATH = "data/processed/drift_report.csv"
ANOMALY_PATH = "data/processed/anomaly_output.csv"

if not os.path.exists(DRIFT_PATH) or not os.path.exists(ANOMALY_PATH):
    st.warning(
        "No reports found. Run the pipeline first from the "
        "**Run Pipeline** page."
    )
    st.stop()

drift_df = pd.read_csv(DRIFT_PATH)
anomaly_df = pd.read_csv(ANOMALY_PATH)

anomaly_count = int((anomaly_df["anomaly"] == -1).sum())
anomaly_pct = anomaly_count / len(anomaly_df)
significant = drift_df[drift_df["drift_status"] == "Significant Drift"]
moderate = drift_df[drift_df["drift_status"] == "Moderate Drift"]

# ---- Executive summary --------------------------------------------------
st.subheader("📋 Executive Summary")

summary_lines = []

if not significant.empty:
    feat_list = ", ".join(significant["feature"].tolist())
    summary_lines.append(
        f"🔴 **Critical:** Significant data drift detected in features: "
        f"**{feat_list}**. Immediate model retraining is recommended."
    )

if not moderate.empty:
    feat_list = ", ".join(moderate["feature"].tolist())
    summary_lines.append(
        f"🟡 **Warning:** Moderate drift in: **{feat_list}**. "
        f"Monitor closely over the next cycle."
    )

if significant.empty and moderate.empty:
    summary_lines.append(
        "🟢 **Stable:** No significant drift detected. "
        "Model performance is within acceptable bounds."
    )

if anomaly_pct > 0.10:
    summary_lines.append(
        f"🔴 **Anomaly Alert:** {anomaly_count:,} anomalies detected "
        f"({anomaly_pct:.1%}) — exceeds the 10% safety threshold."
    )
else:
    summary_lines.append(
        f"🟢 **Anomalies:** {anomaly_count:,} anomalies detected "
        f"({anomaly_pct:.1%}) — within the expected 5% contamination rate."
    )

for line in summary_lines:
    st.markdown(line)

st.divider()

# ---- Per-feature insight cards ------------------------------------------
st.subheader("🔍 Feature-Level Insights")

for _, row in drift_df.iterrows():
    feature = row["feature"]
    psi = row["psi"]
    status = row["drift_status"]
    ks_stat = row.get("ks_statistic", None)
    p_value = row.get("p_value", None)

    status_icon = {
        "No Drift": "🟢",
        "Moderate Drift": "🟡",
        "Significant Drift": "🔴"
    }.get(status, "⚪")

    with st.expander(f"{status_icon} **{feature}** — {status}  (PSI: {psi:.4f})"):
        col1, col2, col3 = st.columns(3)
        col1.metric("PSI Score", f"{psi:.4f}")
        if ks_stat is not None:
            col2.metric("KS Statistic", f"{ks_stat:.4f}")
        if p_value is not None:
            col3.metric("KS p-value", f"{p_value:.4f}")

        # Plain-English explanation
        if status == "Significant Drift":
            st.error(
                f"**Root Cause Analysis:** The distribution of **{feature}** "
                f"in the current production data has shifted substantially "
                f"from the reference baseline (PSI = {psi:.4f} ≥ 0.25). "
                f"This level of drift will degrade model predictions. "
                f"**Action:** Trigger model retraining with recent data."
            )
        elif status == "Moderate Drift":
            st.warning(
                f"**Observation:** **{feature}** shows moderate distribution "
                f"shift (PSI = {psi:.4f}). The model may still be functional "
                f"but performance should be validated. "
                f"**Action:** Schedule retraining in the next cycle."
            )
        else:
            st.success(
                f"**{feature}** is stable (PSI = {psi:.4f} < 0.10). "
                f"No action required."
            )

st.divider()

# ---- Recommended actions ------------------------------------------------
st.subheader("✅ Recommended Actions")

actions = []
if not significant.empty:
    actions.append(
        "1. **Retrain the model immediately** using the most recent 90 days "
        "of production data."
    )
    actions.append(
        "2. **Investigate data pipeline** for ETL changes, upstream schema "
        "drift, or data quality issues in the bronze layer."
    )
if not moderate.empty:
    actions.append(
        "3. **Schedule retraining** in the next pipeline cycle and increase "
        "monitoring frequency."
    )
if anomaly_pct > 0.10:
    actions.append(
        "4. **Review anomalous records** — possible data corruption, "
        "sensor failures, or genuine business anomalies."
    )
if not actions:
    actions.append("✅ System is operating normally. No actions required.")

for action in actions:
    st.markdown(action)
