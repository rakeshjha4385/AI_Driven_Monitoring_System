import os
import streamlit as st
import pandas as pd
from dotenv import load_dotenv

_ENV = os.getenv("ENV", "dev")
load_dotenv(f".env.{_ENV}", override=False)

from src.dashboard.components.sidebar import render_sidebar  # noqa: E402
from src.dashboard.components.metrics import render_drift_kpi_row  # noqa: E402

st.set_page_config(
    page_title="Drift Dashboard", page_icon="📊", layout="wide"
)
render_sidebar()

st.title("📊 Data Drift Monitoring Dashboard")
st.caption(
    "Statistical drift detection using **PSI** (Population Stability Index) "
    "and **KS-test** (Kolmogorov-Smirnov)."
)
st.divider()

DRIFT_REPORT_PATH = "data/processed/drift_report.csv"

if not os.path.exists(DRIFT_REPORT_PATH):
    st.warning(
        "No drift report found. Run the pipeline first from the "
        "**Run Pipeline** page."
    )
    st.stop()

drift_df = pd.read_csv(DRIFT_REPORT_PATH)

# ---- KPI row -------------------------------------------------------------
render_drift_kpi_row(drift_df)
st.divider()

# ---- PSI bar chart -------------------------------------------------------
col_chart, col_table = st.columns([1.4, 1])

with col_chart:
    st.subheader("PSI Scores by Feature")

    # Colour code by drift severity
    def drift_colour(status):
        return {"No Drift": "🟢", "Moderate Drift": "🟡",
                "Significant Drift": "🔴"}.get(status, "⚪")

    chart_df = drift_df.copy()
    chart_df["label"] = chart_df.apply(
        lambda r: f"{drift_colour(r['drift_status'])} {r['feature']}", axis=1
    )
    chart_df = chart_df.set_index("label")

    st.bar_chart(chart_df["psi"], height=320)

    # Threshold reference lines (annotation)
    st.markdown(
        "**Thresholds:** 🟢 < 0.10 No Drift &nbsp;|&nbsp; "
        "🟡 0.10–0.25 Moderate &nbsp;|&nbsp; "
        "🔴 ≥ 0.25 Significant"
    )

with col_table:
    st.subheader("Full Drift Report")

    def highlight_drift(row):
        colour_map = {
            "No Drift": "background-color: #d4edda",
            "Moderate Drift": "background-color: #fff3cd",
            "Significant Drift": "background-color: #f8d7da"
        }
        return [colour_map.get(row["drift_status"], "")] * len(row)

    styled = drift_df.style.apply(highlight_drift, axis=1).format(
        {"psi": "{:.4f}", "ks_statistic": "{:.4f}", "p_value": "{:.4f}"}
    )
    st.dataframe(styled, use_container_width=True, height=320)

st.divider()

# ---- KS statistic chart --------------------------------------------------
st.subheader("KS Test Results")

col_ks, col_pval = st.columns(2)

with col_ks:
    st.markdown("**KS Statistic** (higher = more drift)")
    st.bar_chart(
        drift_df.set_index("feature")["ks_statistic"], height=250
    )

with col_pval:
    st.markdown("**p-value** (< 0.05 = statistically significant drift)")
    st.bar_chart(
        drift_df.set_index("feature")["p_value"], height=250
    )

st.divider()

# ---- Interpretation guide ------------------------------------------------
with st.expander("ℹ️ How to interpret these results"):
    st.markdown("""
    | Metric | Meaning |
    |---|---|
    | **PSI < 0.10** | No meaningful drift — model is stable |
    | **PSI 0.10–0.25** | Moderate drift — monitor closely, consider retraining |
    | **PSI ≥ 0.25** | Significant drift — retrain immediately |
    | **KS p-value < 0.05** | Distributions are statistically different |
    | **KS statistic** | Maximum distance between reference and current CDFs |

    PSI is industry-standard in financial services (credit risk) and MLOps.
    KS-test provides statistical hypothesis testing as a second validation.
    """)
