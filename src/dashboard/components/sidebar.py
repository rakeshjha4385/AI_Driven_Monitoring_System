import os
import streamlit as st
from dotenv import load_dotenv


def render_sidebar():
    """
    Render the persistent sidebar showing system status,
    active cloud provider, and environment controls.
    """
    with st.sidebar:
        st.image(
            "https://img.icons8.com/fluency/96/artificial-intelligence.png",
            width=60
        )
        st.title("AI Monitor")
        st.caption("MTech AI/ML · Semester 4 Dissertation")
        st.divider()

        # ---- Environment & Cloud Provider ---------------------------
        st.subheader("Active Environment")

        env = os.getenv("ENV", "dev")
        provider = os.getenv("CLOUD_PROVIDER", "local").upper()
        mlflow_uri = os.getenv("MLFLOW_TRACKING_URI", "http://localhost:5000")

        provider_icons = {
            "LOCAL": "💻",
            "AWS": "🟠",
            "AZURE": "🔵",
            "GCP": "🟢"
        }
        icon = provider_icons.get(provider, "☁️")

        env_colours = {"dev": "blue", "qa": "orange", "prod": "red"}
        colour = env_colours.get(env, "grey")

        st.markdown(
            f"**Environment:** :{colour}[{env.upper()}]\n\n"
            f"**Cloud Provider:** {icon} {provider}\n\n"
            f"**MLflow:** [{mlflow_uri}]({mlflow_uri})"
        )

        # ---- Data paths ---------------------------------------------
        ref_path = os.getenv("REFERENCE_DATA_PATH", "data/raw/reference_data.csv")
        cur_path = os.getenv("CURRENT_DATA_PATH", "data/raw/current_data.csv")

        with st.expander("Data Paths"):
            st.code(f"Reference : {ref_path}\nCurrent   : {cur_path}")

        st.divider()

        # ---- Quick links --------------------------------------------
        st.subheader("Quick Links")
        st.markdown(
            f"- [MLflow UI]({mlflow_uri})\n"
            "- [Docs](https://mlflow.org/docs/latest/)"
        )

        st.divider()
        st.caption("© 2024 AI-Driven Monitoring System")
