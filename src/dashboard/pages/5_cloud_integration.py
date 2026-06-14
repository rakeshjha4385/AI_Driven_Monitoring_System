import os
import streamlit as st
from dotenv import load_dotenv

_ENV = os.getenv("ENV", "dev")
load_dotenv(f".env.{_ENV}", override=False)

from src.dashboard.components.sidebar import render_sidebar  # noqa: E402

st.set_page_config(
    page_title="Cloud Integration", page_icon="☁️", layout="wide"
)
render_sidebar()

st.title("☁️ Cloud Plug-and-Play Integration")
st.caption(
    "This system connects to **AWS, Azure, or GCP** by changing a single "
    "environment file — **zero code changes required.**"
)
st.divider()

# ---- Current active config ----------------------------------------------
st.subheader("🔧 Currently Active Configuration")

provider = os.getenv("CLOUD_PROVIDER", "local").upper()
env = os.getenv("ENV", "dev")
ref_path = os.getenv("REFERENCE_DATA_PATH", "data/raw/reference_data.csv")
cur_path = os.getenv("CURRENT_DATA_PATH", "data/raw/current_data.csv")
mlflow_uri = os.getenv("MLFLOW_TRACKING_URI", "http://localhost:5000")
sns_arn = os.getenv("AWS_SNS_TOPIC_ARN", "—")
service_bus = os.getenv("AZURE_SERVICE_BUS_QUEUE", "—")
pubsub = os.getenv("GCP_PUBSUB_TOPIC", "—")
slack = "✅ Configured" if os.getenv("SLACK_WEBHOOK_URL") else "—"
email_to = os.getenv("ALERT_EMAIL_TO", "—")

provider_icons = {
    "LOCAL": "💻 Local",
    "AWS": "🟠 Amazon Web Services",
    "AZURE": "🔵 Microsoft Azure",
    "GCP": "🟢 Google Cloud Platform"
}
provider_label = provider_icons.get(provider, f"☁️ {provider}")

col1, col2 = st.columns(2)

with col1:
    st.markdown(f"**Environment:** `{env}`")
    st.markdown(f"**Cloud Provider:** {provider_label}")
    st.markdown(f"**MLflow Tracking URI:** `{mlflow_uri}`")
    st.markdown(f"**Reference Data:** `{ref_path}`")
    st.markdown(f"**Current Data:** `{cur_path}`")

with col2:
    st.markdown(f"**Alert Email To:** `{email_to}`")
    st.markdown(f"**Slack Webhook:** {slack}")
    st.markdown(f"**AWS SNS Topic ARN:** `{sns_arn}`")
    st.markdown(f"**Azure Service Bus Queue:** `{service_bus}`")
    st.markdown(f"**GCP Pub/Sub Topic:** `{pubsub}`")

st.divider()

# ---- Architecture diagram -----------------------------------------------
st.subheader("🏗️ Cloud Integration Architecture")

col_aws, col_azure, col_gcp = st.columns(3)

with col_aws:
    st.markdown("#### 🟠 AWS")
    st.markdown("""
**Bronze Layer**
- Amazon S3 (`s3://bucket/bronze/`)

**Alert Channel**
- Amazon SNS (topic publish)
- Amazon SES (email)

**Secrets**
- AWS Secrets Manager

**Env file:** `.env.qa`
```
CLOUD_PROVIDER=aws
REFERENCE_DATA_PATH=s3://...
AWS_SNS_TOPIC_ARN=arn:aws:sns:...
```
    """)

with col_azure:
    st.markdown("#### 🔵 Azure")
    st.markdown("""
**Bronze Layer**
- Azure Blob Storage (`container/blob`)

**Alert Channel**
- Azure Service Bus (queue)
- SMTP / SendGrid email

**Secrets**
- Azure Key Vault

**Env file:** `.env.azure`
```
CLOUD_PROVIDER=azure
REFERENCE_DATA_PATH=bronze/...
AZURE_SERVICE_BUS_CONNECTION_STRING=...
```
    """)

with col_gcp:
    st.markdown("#### 🟢 GCP")
    st.markdown("""
**Bronze Layer**
- Google Cloud Storage (`gs://bucket/`)

**Alert Channel**
- Cloud Pub/Sub (topic publish)
- SMTP / SendGrid email

**Secrets**
- GCP Secret Manager

**Env file:** `.env.prod`
```
CLOUD_PROVIDER=gcp
REFERENCE_DATA_PATH=gs://...
GCP_PUBSUB_TOPIC=monitoring-alerts
```
    """)

st.divider()

# ---- Alert flow ---------------------------------------------------------
st.subheader("🔔 Alert Flow Diagram")

st.markdown("""
```
Pipeline detects drift / anomaly
            │
            ▼
  check_and_raise_alerts()
            │
            ▼
  AlertDispatcher.dispatch()
     │
     ├── CLOUD_PROVIDER=aws   → SNS topic → subscribed endpoints
     │                        → SES email → stakeholders
     │
     ├── CLOUD_PROVIDER=azure → Service Bus queue → downstream apps
     │                        → SMTP email → stakeholders
     │
     ├── CLOUD_PROVIDER=gcp   → Pub/Sub topic → subscribed services
     │                        → SMTP email → stakeholders
     │
     ├── CLOUD_PROVIDER=local → SMTP email (if configured)
     │
     └── ALL providers        → Slack webhook (if SLACK_WEBHOOK_URL set)
```
""")

st.divider()

# ---- How to switch demo -------------------------------------------------
st.subheader("🔄 How to Switch Cloud Provider (Demo)")

st.markdown("""
No code changes are required. Simply change the `.env` file and restart:
""")

col_cmd1, col_cmd2, col_cmd3 = st.columns(3)

with col_cmd1:
    st.markdown("**Switch to AWS:**")
    st.code("ENV=qa make pipeline", language="bash")
    st.caption("Reads `.env.qa` → routes to S3 + SNS")

with col_cmd2:
    st.markdown("**Switch to GCP:**")
    st.code("ENV=prod make pipeline", language="bash")
    st.caption("Reads `.env.prod` → routes to GCS + Pub/Sub")

with col_cmd3:
    st.markdown("**Back to local:**")
    st.code("ENV=dev make pipeline", language="bash")
    st.caption("Reads `.env.dev` → local filesystem")
