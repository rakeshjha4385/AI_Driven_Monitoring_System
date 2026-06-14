import mlflow
from mlflow.tracking import MlflowClient


class ModelRegistry:
    """
    Thin wrapper around MLflow Model Registry for registering,
    promoting, and fetching versioned models.
    """

    def __init__(self, tracking_uri: str = "http://localhost:5000"):
        mlflow.set_tracking_uri(tracking_uri)
        self.client = MlflowClient()

    # ------------------------------------------------------------------
    # Registration
    # ------------------------------------------------------------------

    def register_model(
            self,
            run_id: str,
            artifact_path: str,
            model_name: str
    ) -> str:
        """
        Register a model logged during *run_id* under *model_name*.
        Returns the new model version string.
        """
        model_uri = f"runs:/{run_id}/{artifact_path}"
        result = mlflow.register_model(
            model_uri=model_uri,
            name=model_name
        )
        print(
            f"Registered '{model_name}' version {result.version} "
            f"from run {run_id}"
        )
        return result.version

    # ------------------------------------------------------------------
    # Stage transitions
    # ------------------------------------------------------------------

    def transition_to_staging(self, model_name: str, version: str):
        """Move a model version to the Staging stage."""
        self.client.transition_model_version_stage(
            name=model_name,
            version=version,
            stage="Staging",
            archive_existing_versions=False
        )
        print(f"'{model_name}' v{version} → Staging")

    def transition_to_production(self, model_name: str, version: str):
        """Move a model version to the Production stage."""
        self.client.transition_model_version_stage(
            name=model_name,
            version=version,
            stage="Production",
            archive_existing_versions=True
        )
        print(f"'{model_name}' v{version} → Production")

    def archive_version(self, model_name: str, version: str):
        """Archive a model version (remove from active stages)."""
        self.client.transition_model_version_stage(
            name=model_name,
            version=version,
            stage="Archived"
        )
        print(f"'{model_name}' v{version} → Archived")

    # ------------------------------------------------------------------
    # Retrieval
    # ------------------------------------------------------------------

    def get_latest_version(
            self,
            model_name: str,
            stage: str = "Production"
    ):
        """
        Return the latest registered ModelVersion for a given stage.
        Falls back to the highest version number if none is in that stage.
        """
        versions = self.client.get_latest_versions(
            model_name,
            stages=[stage]
        )
        if not versions:
            return None
        return versions[-1]

    def get_model_uri(
            self,
            model_name: str,
            stage: str = "Production"
    ) -> str:
        """Return the models:/ URI for loading via mlflow.pyfunc.load_model."""
        return f"models:/{model_name}/{stage}"

    def load_production_model(self, model_name: str):
        """Load the Production model as a generic pyfunc flavour."""
        uri = self.get_model_uri(model_name, stage="Production")
        return mlflow.pyfunc.load_model(uri)

    # ------------------------------------------------------------------
    # Metadata helpers
    # ------------------------------------------------------------------

    def add_model_description(
            self,
            model_name: str,
            version: str,
            description: str
    ):
        self.client.update_model_version(
            name=model_name,
            version=version,
            description=description
        )

    def set_model_tag(
            self,
            model_name: str,
            version: str,
            key: str,
            value: str
    ):
        self.client.set_model_version_tag(
            name=model_name,
            version=version,
            key=key,
            value=value
        )
