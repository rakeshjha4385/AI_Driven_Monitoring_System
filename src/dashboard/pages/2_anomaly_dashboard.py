import os
import streamlit as st
import pandas as pd
from dotenv import load_dotenv

_ENV = os.getenv("ENV", "dev")
load_dotenv(f".env.{_ENV}", override=False)

from src.dashboard.components.sidebar import render_sidebar  # noqa: E402
from src.dashboard.components.metrics import render_kpi_row  # noqa: E402

st.set_page_config(
    page_title="Anomaly Dashboard", page_icon="🚨", layout="wide"
)
render_sidebar()

st.title("🚨 Anomaly Detection Dashboard")
st.caption(
    "Isolation Forest anomaly detection — contamination threshold: **5%**"
)
st.divider()

ANOMALY_PATH = "data/processed/anomaly_output.csv"

if not os.path.exists(ANOMALY_PATH):
    st.warning(
        "No anomaly report found. Run the pipeline first from the "
        "**Run Pipeline** page."
    )
    st.stop()

df = pd.read_csv(ANOMALY_PATH)
total_records = len(df)
anomalies = int((df["anomaly"] == -1).sum())
anomaly_pct = anomalies / total_records if total_records > 0 else 0

# ---- KPI row -------------------------------------------------------------
render_kpi_row(total_records, anomalies, anomaly_pct)
st.divider()

# ---- Anomaly distribution by feature -------------------------------------
col_scatter, col_dist = st.columns(2)

with col_scatter:
    st.subheader("Sales vs Inventory (Anomalies Highlighted)")
    plot_df = df[["sales", "inventory", "anomaly"]].copy()
    plot_df["type"] = plot_df["anomaly"].map({1: "Normal", -1: "Anomaly"})

    normal_df = plot_df[plot_df["anomaly"] == 1]
    anomaly_df = plot_df[plot_df["anomaly"] == -1]

    import io
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(figsize=(6, 4))
        ax.scatter(
            normal_df["sales"], normal_df["inventory"],
            c="#2196F3", alpha=0.4, s=10, label="Normal"
        )
        ax.scatter(
            anomaly_df["sales"], anomaly_df["inventory"],
            c="#F44336", alpha=0.9, s=30, label="Anomaly", marker="x"
        )
        ax.set_xlabel("Sales")
        ax.set_ylabel("Inventory")
        ax.legend()
        ax.set_title("Anomaly Distribution")
        st.pyplot(fig)
        plt.close(fig)
    except ImportError:
        st.info("Install matplotlib for scatter plot.")
        st.bar_chart(plot_df.groupby("type").size())

with col_dist:
    st.subheader("Anomaly Count by Category")
    if "category_id" in df.columns:
        cat_anomalies = (
            df[df["anomaly"] == -1]
            .groupby("category_id")
            .size()
            .rename("Anomaly Count")
        )
        st.bar_chart(cat_anomalies, height=300)
    else:
        st.bar_chart(
            df.groupby("anomaly").size().rename(
                index={1: "Normal", -1: "Anomaly"}
            ),
            height=300
        )

st.divider()

# ---- Anomaly records table -----------------------------------------------
st.subheader(f"Anomalous Records ({anomalies:,} rows)")

anomaly_df_display = df[df["anomaly"] == -1].reset_index(drop=True)

# Colour anomaly column red
styled = anomaly_df_display.style.map(
    lambda v: "background-color:#f8d7da; color:#721c24"
    if v == -1 else "",
    subset=["anomaly"]
)
st.dataframe(styled, use_container_width=True, height=350)

st.download_button(
    label="⬇  Download Anomaly Records CSV",
    data=anomaly_df_display.to_csv(index=False),
    file_name="anomaly_records.csv",
    mime="text/csv"
)
