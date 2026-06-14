import pandas as pd
from src.cloud.storage_reader import BronzeLayerReader


def load_data(path: str) -> pd.DataFrame:
    """
    Load a CSV from the bronze layer using the cloud-aware reader.
    The active provider is resolved automatically from CLOUD_PROVIDER.

    Works unchanged for local paths; route to S3/Blob/GCS when deployed.
    """
    reader = BronzeLayerReader()
    return reader.read_csv(path)