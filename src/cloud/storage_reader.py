"""
Bronze Layer Storage Reader
============================
Unified interface for reading raw data from the bronze layer regardless
of where the pipeline is deployed.

Supported providers (set via CLOUD_PROVIDER env var):
  local   – plain filesystem  (default, no extra deps)
  aws     – Amazon S3         (requires: boto3)
  azure   – Azure Blob Storage (requires: azure-storage-blob)
  gcp     – Google Cloud Storage (requires: google-cloud-storage)

Usage
-----
    from src.cloud.storage_reader import BronzeLayerReader

    reader = BronzeLayerReader()               # reads CLOUD_PROVIDER from env
    df = reader.read_csv("path/to/file.csv")   # works for all providers
"""

import io
import os
import pandas as pd
from src.utils.logger import get_logger

logger = get_logger(__name__)

# Map env value → canonical provider key
_PROVIDER_ALIASES = {
    "aws": "aws",
    "s3": "aws",
    "azure": "azure",
    "blob": "azure",
    "azureblob": "azure",
    "gcp": "gcp",
    "gcs": "gcp",
    "google": "gcp",
    "local": "local",
    "": "local",
}


class BronzeLayerReader:
    """
    Cloud-agnostic bronze-layer reader.
    All read methods return a pandas DataFrame.
    """

    def __init__(self, provider: str = None):
        raw = (provider or os.getenv("CLOUD_PROVIDER", "local")).lower().strip()
        self.provider = _PROVIDER_ALIASES.get(raw, "local")
        logger.info(f"BronzeLayerReader initialised — provider: {self.provider}")

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def read_csv(self, path: str, **pandas_kwargs) -> pd.DataFrame:
        """
        Read a CSV from the bronze layer and return a DataFrame.

        Parameters
        ----------
        path         : file path relative to storage root
                       - local : relative or absolute filesystem path
                       - aws   : s3://bucket/key
                       - azure : container/blob_name  (uses AZURE_STORAGE_CONTAINER)
                       - gcp   : gs://bucket/blob  OR  bucket/blob
        pandas_kwargs: forwarded to pd.read_csv
        """
        logger.info(f"Reading bronze CSV [{self.provider}]: {path}")

        if self.provider == "aws":
            return self._read_s3(path, **pandas_kwargs)
        elif self.provider == "azure":
            return self._read_azure_blob(path, **pandas_kwargs)
        elif self.provider == "gcp":
            return self._read_gcs(path, **pandas_kwargs)
        else:
            return self._read_local(path, **pandas_kwargs)

    # ------------------------------------------------------------------
    # Provider implementations
    # ------------------------------------------------------------------

    # ---- Local -------------------------------------------------------

    @staticmethod
    def _read_local(path: str, **kwargs) -> pd.DataFrame:
        return pd.read_csv(path, **kwargs)

    # ---- AWS S3 ------------------------------------------------------

    def _read_s3(self, path: str, **kwargs) -> pd.DataFrame:
        """
        path can be:
          s3://bucket-name/prefix/file.csv
          bucket-name/prefix/file.csv
        """
        try:
            import boto3
        except ImportError:
            raise ImportError(
                "boto3 is required for AWS provider. "
                "Install: pip install boto3"
            )

        # Parse bucket + key
        if path.startswith("s3://"):
            path = path[5:]
        bucket, key = path.split("/", 1)

        session = boto3.Session(
            aws_access_key_id=os.getenv("AWS_ACCESS_KEY_ID"),
            aws_secret_access_key=os.getenv("AWS_SECRET_ACCESS_KEY"),
            region_name=os.getenv("AWS_REGION", "us-east-1")
        )
        s3 = session.client("s3")
        response = s3.get_object(Bucket=bucket, Key=key)
        body = response["Body"].read()
        logger.info(f"S3 read complete: s3://{bucket}/{key}")
        return pd.read_csv(io.BytesIO(body), **kwargs)

    # ---- Azure Blob Storage ------------------------------------------

    def _read_azure_blob(self, path: str, **kwargs) -> pd.DataFrame:
        """
        path can be:
          container/blob_name
          blob_name  (container read from AZURE_STORAGE_CONTAINER)
        """
        try:
            from azure.storage.blob import BlobServiceClient
        except ImportError:
            raise ImportError(
                "azure-storage-blob is required for Azure provider. "
                "Install: pip install azure-storage-blob"
            )

        conn_str = os.getenv("AZURE_STORAGE_CONNECTION_STRING")
        account_url = os.getenv("AZURE_STORAGE_ACCOUNT_URL")

        if conn_str:
            client = BlobServiceClient.from_connection_string(conn_str)
        elif account_url:
            from azure.identity import DefaultAzureCredential
            client = BlobServiceClient(
                account_url=account_url,
                credential=DefaultAzureCredential()
            )
        else:
            raise EnvironmentError(
                "Set AZURE_STORAGE_CONNECTION_STRING or "
                "AZURE_STORAGE_ACCOUNT_URL in your environment."
            )

        default_container = os.getenv("AZURE_STORAGE_CONTAINER", "bronze")
        if "/" in path:
            container, blob_name = path.split("/", 1)
        else:
            container, blob_name = default_container, path

        blob_client = client.get_blob_client(
            container=container, blob=blob_name
        )
        data = blob_client.download_blob().readall()
        logger.info(f"Azure Blob read complete: {container}/{blob_name}")
        return pd.read_csv(io.BytesIO(data), **kwargs)

    # ---- GCP Cloud Storage ------------------------------------------

    def _read_gcs(self, path: str, **kwargs) -> pd.DataFrame:
        """
        path can be:
          gs://bucket-name/blob
          bucket-name/blob
        """
        try:
            from google.cloud import storage as gcs
        except ImportError:
            raise ImportError(
                "google-cloud-storage is required for GCP provider. "
                "Install: pip install google-cloud-storage"
            )

        if path.startswith("gs://"):
            path = path[5:]
        bucket_name, blob_name = path.split("/", 1)

        client = gcs.Client(project=os.getenv("GCP_PROJECT_ID"))
        bucket = client.bucket(bucket_name)
        blob = bucket.blob(blob_name)
        data = blob.download_as_bytes()
        logger.info(f"GCS read complete: gs://{bucket_name}/{blob_name}")
        return pd.read_csv(io.BytesIO(data), **kwargs)
