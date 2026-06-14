"""
Secrets Manager
===============
Fetch secrets from the cloud-native secret store for the active provider.

Supported providers (CLOUD_PROVIDER env var):
  aws   – AWS Secrets Manager
  azure – Azure Key Vault
  gcp   – GCP Secret Manager
  local – environment variables / .env file  (dev fallback)

Usage
-----
    from src.utils.secrets_manager import get_secret

    api_key = get_secret("OPENAI_API_KEY")
"""

import os
from src.utils.logger import get_logger

logger = get_logger(__name__)

_PROVIDER_ALIASES = {
    "aws": "aws", "s3": "aws",
    "azure": "azure", "blob": "azure",
    "gcp": "gcp", "gcs": "gcp",
    "local": "local", "": "local",
}


def get_secret(secret_name: str, provider: str = None) -> str:
    """
    Retrieve a secret value by name from the appropriate store.

    Parameters
    ----------
    secret_name : the key / secret ID to look up
    provider    : override CLOUD_PROVIDER; defaults to env var

    Returns
    -------
    Secret value as a string, or None if not found.
    """
    raw = (provider or os.getenv("CLOUD_PROVIDER", "local")).lower().strip()
    resolved_provider = _PROVIDER_ALIASES.get(raw, "local")

    if resolved_provider == "aws":
        return _get_aws_secret(secret_name)
    elif resolved_provider == "azure":
        return _get_azure_secret(secret_name)
    elif resolved_provider == "gcp":
        return _get_gcp_secret(secret_name)
    else:
        return _get_env_secret(secret_name)


# ------------------------------------------------------------------
# Local / env
# ------------------------------------------------------------------

def _get_env_secret(name: str) -> str:
    value = os.getenv(name)
    if not value:
        logger.warning(f"Secret '{name}' not found in environment variables.")
    return value


# ------------------------------------------------------------------
# AWS Secrets Manager
# ------------------------------------------------------------------

def _get_aws_secret(secret_name: str) -> str:
    """
    Fetch a secret from AWS Secrets Manager.
    Expects the secret to be stored as a plain-text string or JSON key.
    """
    try:
        import boto3  # type: ignore[import-untyped]
        import json as _json
        from botocore.exceptions import ClientError  # type: ignore[import-untyped]
    except ImportError:
        logger.warning(
            "boto3 not installed — falling back to env variable for "
            f"'{secret_name}'."
        )
        return _get_env_secret(secret_name)

    region = os.getenv("AWS_REGION", "us-east-1")
    client = boto3.client(
        "secretsmanager",
        region_name=region,
        aws_access_key_id=os.getenv("AWS_ACCESS_KEY_ID"),
        aws_secret_access_key=os.getenv("AWS_SECRET_ACCESS_KEY")
    )

    try:
        response = client.get_secret_value(SecretId=secret_name)
        secret = response.get("SecretString") or ""

        # If the secret is JSON, try extracting by key name
        try:
            parsed = _json.loads(secret)
            return parsed.get(secret_name, secret)
        except (_json.JSONDecodeError, AttributeError):
            return secret

    except ClientError as exc:
        logger.error(
            f"AWS Secrets Manager error for '{secret_name}': {exc}"
        )
        return _get_env_secret(secret_name)


# ------------------------------------------------------------------
# Azure Key Vault
# ------------------------------------------------------------------

def _get_azure_secret(secret_name: str) -> str:
    """
    Fetch a secret from Azure Key Vault.
    Requires AZURE_KEY_VAULT_URL env var.
    """
    vault_url = os.getenv("AZURE_KEY_VAULT_URL")
    if not vault_url:
        logger.warning(
            "AZURE_KEY_VAULT_URL not set — falling back to env variable "
            f"for '{secret_name}'."
        )
        return _get_env_secret(secret_name)

    try:
        from azure.keyvault.secrets import SecretClient  # type: ignore[import-untyped]
        from azure.identity import DefaultAzureCredential  # type: ignore[import-untyped]
    except ImportError:
        logger.warning(
            "azure-keyvault-secrets / azure-identity not installed — "
            f"falling back to env variable for '{secret_name}'."
        )
        return _get_env_secret(secret_name)

    try:
        credential = DefaultAzureCredential()
        client = SecretClient(vault_url=vault_url, credential=credential)
        # Azure Key Vault names use hyphens, not underscores
        kv_name = secret_name.replace("_", "-")
        secret = client.get_secret(kv_name)
        return secret.value
    except Exception as exc:
        logger.error(
            f"Azure Key Vault error for '{secret_name}': {exc}"
        )
        return _get_env_secret(secret_name)


# ------------------------------------------------------------------
# GCP Secret Manager
# ------------------------------------------------------------------

def _get_gcp_secret(secret_name: str) -> str:
    """
    Fetch a secret from GCP Secret Manager.
    Requires GCP_PROJECT_ID env var.
    """
    project_id = os.getenv("GCP_PROJECT_ID")
    if not project_id:
        logger.warning(
            "GCP_PROJECT_ID not set — falling back to env variable "
            f"for '{secret_name}'."
        )
        return _get_env_secret(secret_name)

    try:
        from google.cloud import secretmanager
    except ImportError:
        logger.warning(
            "google-cloud-secret-manager not installed — "
            f"falling back to env variable for '{secret_name}'."
        )
        return _get_env_secret(secret_name)

    try:
        client = secretmanager.SecretManagerServiceClient()
        name = (
            f"projects/{project_id}/secrets/{secret_name}/versions/latest"
        )
        response = client.access_secret_version(request={"name": name})
        return response.payload.data.decode("utf-8")
    except Exception as exc:
        logger.error(
            f"GCP Secret Manager error for '{secret_name}': {exc}"
        )
        return _get_env_secret(secret_name)
