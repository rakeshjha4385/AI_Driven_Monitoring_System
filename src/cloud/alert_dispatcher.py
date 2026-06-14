"""
Cloud Alert Dispatcher
======================
Sends alert notifications to stakeholders via the appropriate
cloud-native messaging service for the deployed environment.

Supported providers (CLOUD_PROVIDER env var):
  aws   – Amazon SNS topic publish  +  SES email
  azure – Azure Service Bus queue   +  SendGrid / SMTP email
  gcp   – Google Cloud Pub/Sub      +  SendGrid / SMTP email
  local – SMTP email only           (dev / CI fallback)

Additional universal channels (all providers):
  Slack – HTTP webhook (set SLACK_WEBHOOK_URL)

Usage
-----
    from src.cloud.alert_dispatcher import AlertDispatcher

    dispatcher = AlertDispatcher()
    dispatcher.dispatch(alerts, metrics, run_id="abc123")
"""

import os
import json
import smtplib
import urllib.request
from datetime import datetime, timezone
from email.mime.multipart import MIMEMultipart
from email.mime.text import MIMEText

from src.utils.logger import get_logger

logger = get_logger(__name__)

_PROVIDER_ALIASES = {
    "aws": "aws", "s3": "aws",
    "azure": "azure", "blob": "azure",
    "gcp": "gcp", "gcs": "gcp",
    "local": "local", "": "local",
}


class AlertDispatcher:
    """
    Cloud-agnostic alert dispatcher.
    Call dispatch() — it routes to the correct cloud service automatically.
    """

    def __init__(self, provider: str = None):
        raw = (provider or os.getenv("CLOUD_PROVIDER", "local")).lower().strip()
        self.provider = _PROVIDER_ALIASES.get(raw, "local")
        logger.info(f"AlertDispatcher initialised — provider: {self.provider}")

    # ------------------------------------------------------------------
    # Main entry point
    # ------------------------------------------------------------------

    def dispatch(
            self,
            alerts: list,
            metrics: dict = None,
            run_id: str = None
    ):
        """
        Send all triggered alerts to stakeholders.

        Parameters
        ----------
        alerts  : list of alert message strings
        metrics : optional metrics dict for context
        run_id  : MLflow run ID for traceability
        """
        if not alerts:
            logger.info("No alerts to dispatch.")
            return

        subject = (
            f"[AI Monitor] {len(alerts)} Alert(s) triggered "
            f"— {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M UTC')}"
        )
        body = self._build_message_body(alerts, metrics, run_id)

        logger.info(
            f"Dispatching {len(alerts)} alert(s) via [{self.provider}]"
        )

        # ---- Cloud-native channel ------------------------------------
        if self.provider == "aws":
            self._send_aws_sns(subject, body)
            self._send_aws_ses(subject, body)
        elif self.provider == "azure":
            self._send_azure_service_bus(subject, body)
            self._send_smtp(subject, body)
        elif self.provider == "gcp":
            self._send_gcp_pubsub(subject, body)
            self._send_smtp(subject, body)
        else:
            self._send_smtp(subject, body)

        # ---- Universal Slack channel (any provider) ------------------
        self._send_slack(alerts, metrics, run_id)

    # ------------------------------------------------------------------
    # Message builder
    # ------------------------------------------------------------------

    @staticmethod
    def _build_message_body(
            alerts: list,
            metrics: dict,
            run_id: str
    ) -> str:
        lines = [
            "AI-Driven Monitoring System — Alert Report",
            "=" * 60,
            f"Timestamp : {datetime.now(timezone.utc).isoformat()}",
            f"MLflow Run: {run_id or 'N/A'}",
            f"Provider  : {os.getenv('CLOUD_PROVIDER', 'local')}",
            f"Environment: {os.getenv('ENV', 'dev')}",
            "",
            "TRIGGERED ALERTS",
            "-" * 60,
        ]
        for i, alert in enumerate(alerts, 1):
            lines.append(f"  {i}. {alert}")

        if metrics:
            lines += [
                "",
                "KEY METRICS",
                "-" * 60,
            ]
            for k, v in metrics.items():
                lines.append(f"  {k}: {v}")

        lines += [
            "",
            "View full run at:",
            f"  {os.getenv('MLFLOW_TRACKING_URI', 'http://localhost:5000')}"
            f"/#/experiments/1",
        ]
        return "\n".join(lines)

    # ------------------------------------------------------------------
    # AWS
    # ------------------------------------------------------------------

    def _send_aws_sns(self, subject: str, body: str):
        topic_arn = os.getenv("AWS_SNS_TOPIC_ARN")
        if not topic_arn:
            logger.warning(
                "AWS_SNS_TOPIC_ARN not set — skipping SNS notification."
            )
            return
        try:
            import boto3
            client = boto3.client(
                "sns",
                region_name=os.getenv("AWS_REGION", "us-east-1"),
                aws_access_key_id=os.getenv("AWS_ACCESS_KEY_ID"),
                aws_secret_access_key=os.getenv("AWS_SECRET_ACCESS_KEY")
            )
            client.publish(
                TopicArn=topic_arn,
                Subject=subject[:100],
                Message=body
            )
            logger.info(f"SNS alert published to {topic_arn}")
        except Exception as exc:
            logger.error(f"SNS publish failed: {exc}")

    def _send_aws_ses(self, subject: str, body: str):
        recipients = _parse_recipients(os.getenv("ALERT_EMAIL_TO", ""))
        sender = os.getenv("ALERT_EMAIL_FROM", "")
        if not recipients or not sender:
            return
        try:
            import boto3
            client = boto3.client(
                "ses",
                region_name=os.getenv("AWS_REGION", "us-east-1"),
                aws_access_key_id=os.getenv("AWS_ACCESS_KEY_ID"),
                aws_secret_access_key=os.getenv("AWS_SECRET_ACCESS_KEY")
            )
            client.send_email(
                Source=sender,
                Destination={"ToAddresses": recipients},
                Message={
                    "Subject": {"Data": subject},
                    "Body": {"Text": {"Data": body}}
                }
            )
            logger.info(f"SES email sent to {recipients}")
        except Exception as exc:
            logger.error(f"SES email failed: {exc}")

    # ------------------------------------------------------------------
    # Azure
    # ------------------------------------------------------------------

    def _send_azure_service_bus(self, subject: str, body: str):
        conn_str = os.getenv("AZURE_SERVICE_BUS_CONNECTION_STRING")
        queue_name = os.getenv("AZURE_SERVICE_BUS_QUEUE", "monitoring-alerts")
        if not conn_str:
            logger.warning(
                "AZURE_SERVICE_BUS_CONNECTION_STRING not set — "
                "skipping Service Bus notification."
            )
            return
        try:
            from azure.servicebus import ServiceBusClient, ServiceBusMessage
            payload = json.dumps({"subject": subject, "body": body})
            with ServiceBusClient.from_connection_string(conn_str) as sbc:
                with sbc.get_queue_sender(queue_name) as sender:
                    sender.send_messages(ServiceBusMessage(payload))
            logger.info(
                f"Azure Service Bus message sent to queue '{queue_name}'"
            )
        except Exception as exc:
            logger.error(f"Azure Service Bus send failed: {exc}")

    # ------------------------------------------------------------------
    # GCP
    # ------------------------------------------------------------------

    def _send_gcp_pubsub(self, subject: str, body: str):
        project_id = os.getenv("GCP_PROJECT_ID")
        topic_id = os.getenv("GCP_PUBSUB_TOPIC", "monitoring-alerts")
        if not project_id:
            logger.warning(
                "GCP_PROJECT_ID not set — skipping Pub/Sub notification."
            )
            return
        try:
            from google.cloud import pubsub_v1
            publisher = pubsub_v1.PublisherClient()
            topic_path = publisher.topic_path(project_id, topic_id)
            payload = json.dumps(
                {"subject": subject, "body": body}
            ).encode("utf-8")
            future = publisher.publish(topic_path, payload)
            message_id = future.result()
            logger.info(
                f"GCP Pub/Sub message published to {topic_path}: "
                f"message_id={message_id}"
            )
        except Exception as exc:
            logger.error(f"GCP Pub/Sub publish failed: {exc}")

    # ------------------------------------------------------------------
    # SMTP (universal email fallback)
    # ------------------------------------------------------------------

    def _send_smtp(self, subject: str, body: str):
        smtp_host = os.getenv("SMTP_HOST")
        smtp_port = int(os.getenv("SMTP_PORT", "587"))
        smtp_user = os.getenv("SMTP_USER")
        smtp_pass = os.getenv("SMTP_PASSWORD")
        sender = os.getenv("ALERT_EMAIL_FROM", smtp_user or "")
        recipients = _parse_recipients(os.getenv("ALERT_EMAIL_TO", ""))

        if not smtp_host or not recipients or not sender:
            logger.warning(
                "SMTP not fully configured (SMTP_HOST / ALERT_EMAIL_FROM / "
                "ALERT_EMAIL_TO) — skipping email notification."
            )
            return

        try:
            msg = MIMEMultipart()
            msg["From"] = sender
            msg["To"] = ", ".join(recipients)
            msg["Subject"] = subject
            msg.attach(MIMEText(body, "plain"))

            with smtplib.SMTP(smtp_host, smtp_port) as server:
                server.ehlo()
                server.starttls()
                if smtp_user and smtp_pass:
                    server.login(smtp_user, smtp_pass)
                server.sendmail(sender, recipients, msg.as_string())

            logger.info(f"SMTP email sent to {recipients}")
        except Exception as exc:
            logger.error(f"SMTP email failed: {exc}")

    # ------------------------------------------------------------------
    # Slack (universal webhook — works on any provider)
    # ------------------------------------------------------------------

    def _send_slack(
            self,
            alerts: list,
            metrics: dict,
            run_id: str
    ):
        webhook_url = os.getenv("SLACK_WEBHOOK_URL")
        if not webhook_url:
            return

        env = os.getenv("ENV", "dev")
        mlflow_uri = os.getenv("MLFLOW_TRACKING_URI", "http://localhost:5000")

        # Build Slack Block Kit message
        alert_text = "\n".join(f"• {a}" for a in alerts)
        blocks = [
            {
                "type": "header",
                "text": {
                    "type": "plain_text",
                    "text": f":rotating_light: AI Monitor — {len(alerts)} Alert(s)"
                }
            },
            {
                "type": "section",
                "fields": [
                    {"type": "mrkdwn", "text": f"*Environment:* {env}"},
                    {"type": "mrkdwn", "text": f"*Provider:* {self.provider}"},
                    {"type": "mrkdwn", "text": f"*Run ID:* {run_id or 'N/A'}"},
                    {
                        "type": "mrkdwn",
                        "text": f"*Time:* "
                                f"{datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M UTC')}"
                    }
                ]
            },
            {
                "type": "section",
                "text": {
                    "type": "mrkdwn",
                    "text": f"*Alerts:*\n{alert_text}"
                }
            },
            {
                "type": "actions",
                "elements": [
                    {
                        "type": "button",
                        "text": {"type": "plain_text", "text": "View in MLflow"},
                        "url": f"{mlflow_uri}/#/experiments/1"
                    }
                ]
            }
        ]

        payload = json.dumps({"blocks": blocks}).encode("utf-8")
        req = urllib.request.Request(
            webhook_url,
            data=payload,
            headers={"Content-Type": "application/json"},
            method="POST"
        )
        try:
            with urllib.request.urlopen(req, timeout=10) as resp:
                logger.info(
                    f"Slack alert sent — HTTP {resp.status}"
                )
        except Exception as exc:
            logger.error(f"Slack webhook failed: {exc}")


# ------------------------------------------------------------------
# Helpers
# ------------------------------------------------------------------

def _parse_recipients(raw: str) -> list:
    """Parse comma-separated email list from env var."""
    return [e.strip() for e in raw.split(",") if e.strip()]
