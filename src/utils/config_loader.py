import os
from dotenv import load_dotenv


def load_environment(env_name: str):
    env_file = f".env.{env_name}"
    load_dotenv(env_file)

    return {
        "environment": os.getenv("ENV"),
        "cloud_provider": os.getenv("CLOUD_PROVIDER"),
        "storage_path": os.getenv("STORAGE_PATH"),
        "mlflow_uri": os.getenv("MLFLOW_TRACKING_URI"),
        "kafka_broker": os.getenv("KAFKA_BROKER"),
        "openai_api_key": os.getenv("OPENAI_API_KEY")
    }