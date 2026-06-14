from setuptools import setup, find_packages

setup(
    name="ai-monitoring-system",
    version="1.0.0",
    description="AI-Driven Monitoring System — MTech AI/ML Dissertation",
    python_requires=">=3.11",
    packages=find_packages(where=".", include=["src*"]),
    install_requires=[
        "scikit-learn",
        "numpy",
        "pandas",
        "streamlit",
        "mlflow",
        "shap",
        "lime",
        "python-dotenv",
        "ollama",
    ],
    extras_require={
        "aws":   ["boto3"],
        "azure": ["azure-storage-blob", "azure-identity",
                  "azure-keyvault-secrets", "azure-servicebus"],
        "gcp":   ["google-cloud-storage", "google-cloud-pubsub",
                  "google-cloud-secret-manager"],
        "dev":   ["pytest", "pytest-cov", "flake8", "black"],
    },
    entry_points={
        "console_scripts": [
            "ai-monitoring=src.main:main",
        ],
    },
)
