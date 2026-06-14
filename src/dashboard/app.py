import os
import streamlit as st
from dotenv import load_dotenv

# Load environment
_ENV = os.getenv("ENV", "dev")
load_dotenv(f".env.{_ENV}", override=False)

from src.dashboard.components.sidebar import render_sidebar  # noqa: E402

st.set_page_config(
    page_title="AI Intelligent Monitoring System",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded"
)

render_sidebar()

# ---- Hero header --------------------------------------------------------
st.title("🤖 AI-Driven Intelligent Monitoring System")
st.caption("MTech AI/ML · Semester 4 Dissertation Project")
st.divider()

# ---- System overview ----------------------------------------------------
col1, col2, col3 = st.columns(3)

with col1:
    st.info(
        "**📊 Drift Detection**\n\n"
        "PSI + KS-test based statistical drift monitoring "
        "across all bronze-layer features."
    )

with col2:
    st.warning(
        "**🚨 Anomaly Detection**\n\n"
        "Isolation Forest detects point anomalies in real-time "
        "production data."
    )

with col3:
    st.success(
        "**☁️ Cloud-Agnostic**\n\n"
        "Plug into AWS, Azure, or GCP by changing a single "
        "environment file — zero code changes."
    )

st.divider()

# ---- Architecture diagram -----------------------------------------------
st.subheader("Pipeline Architecture")
st.markdown("""
```
Bronze Layer (S3 / Azure Blob / GCS / Local)
        │
        ▼
┌───────────────────────────────────────────────┐
│           AI Monitoring Pipeline              │
│                                               │
│  Data Validation → Feature Engineering       │
│         │                                     │
│  ┌──────┴──────────────────────────┐          │
│  │  Drift Detection                │          │
│  │  PSI + KS Test per feature      │          │
│  └──────────────────────────────┬──┘          │
│                                 │              │
│  ┌──────────────────────────────▼──┐          │
│  │  Anomaly Detection              │          │
│  │  Isolation Forest               │          │
│  └─────────────────────────────┬───┘          │
│                                 │              │
│  Alert Engine ──────────────────┘              │
│  (SNS / Service Bus / Pub/Sub / SMTP / Slack)  │
└───────────────────────────────────────────────┘
        │
        ▼
   MLflow Tracking Server
   (Params · Metrics · Artifacts · Model Registry)
```
""")

st.divider()

# ---- Cloud plug-and-play explainer --------------------------------------
st.subheader("☁️ Cloud Plug-and-Play — How It Works")

tab_local, tab_aws, tab_azure, tab_gcp = st.tabs(
    ["💻 Local", "🟠 AWS", "🔵 Azure", "🟢 GCP"]
)

with tab_local:
    st.markdown("**No cloud credentials needed — works out of the box.**")
    st.code(
        "# .env.dev\n"
        "ENV=dev\n"
        "CLOUD_PROVIDER=local\n"
        "REFERENCE_DATA_PATH=data/raw/reference_data.csv\n"
        "CURRENT_DATA_PATH=data/raw/current_data.csv\n"
        "MLFLOW_TRACKING_URI=http://localhost:5000",
        language="bash"
    )

with tab_aws:
    st.markdown("**Switch to AWS — S3 bronze layer + SNS alerts.**")
    st.code(
        "# .env.qa\n"
        "ENV=qa\n"
        "CLOUD_PROVIDER=aws\n"
        "REFERENCE_DATA_PATH=s3://my-bucket/bronze/reference.csv\n"
        "CURRENT_DATA_PATH=s3://my-bucket/bronze/current.csv\n"
        "AWS_ACCESS_KEY_ID=...\n"
        "AWS_SECRET_ACCESS_KEY=...\n"
        "AWS_SNS_TOPIC_ARN=arn:aws:sns:us-east-1:123:alerts\n"
        "ALERT_EMAIL_TO=team@company.com",
        language="bash"
    )

with tab_azure:
    st.markdown("**Switch to Azure — Blob Storage + Service Bus alerts.**")
    st.code(
        "# .env.azure\n"
        "ENV=prod\n"
        "CLOUD_PROVIDER=azure\n"
        "REFERENCE_DATA_PATH=bronze/reference.csv\n"
        "CURRENT_DATA_PATH=bronze/current.csv\n"
        "AZURE_STORAGE_CONNECTION_STRING=...\n"
        "AZURE_STORAGE_CONTAINER=bronze\n"
        "AZURE_SERVICE_BUS_CONNECTION_STRING=...\n"
        "ALERT_EMAIL_TO=team@company.com",
        language="bash"
    )

with tab_gcp:
    st.markdown("**Switch to GCP — GCS bronze layer + Pub/Sub alerts.**")
    st.code(
        "# .env.prod\n"
        "ENV=prod\n"
        "CLOUD_PROVIDER=gcp\n"
        "REFERENCE_DATA_PATH=gs://my-bucket/bronze/reference.csv\n"
        "CURRENT_DATA_PATH=gs://my-bucket/bronze/current.csv\n"
        "GCP_PROJECT_ID=my-project\n"
        "GOOGLE_APPLICATION_CREDENTIALS=/secrets/sa.json\n"
        "GCP_PUBSUB_TOPIC=monitoring-alerts\n"
        "ALERT_EMAIL_TO=team@company.com",
        language="bash"
    )

st.divider()
st.markdown(
    "👈 **Select a page from the left sidebar to run the pipeline "
    "or explore the dashboards.**"
)
