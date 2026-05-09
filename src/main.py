import argparse
from utils.config_loader import load_environment


def main(env: str):
    config = load_environment(env)

    print(f"Running in environment: {config['environment']}")
    print(f"Cloud provider: {config['cloud_provider']}")

    # Start orchestration
    # Ingestion
    # Preprocessing
    # Anomaly Detection
    # Drift Detection
    # Explainability
    # Dashboard Updates


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--env", required=True)

    args = parser.parse_args()

    main(args.env)