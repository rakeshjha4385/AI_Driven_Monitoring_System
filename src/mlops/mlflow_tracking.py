import mlflow


class MLflowTracker:

    def __init__(self, tracking_uri):
        mlflow.set_tracking_uri(tracking_uri)

    def log_model(self, model_name, metrics):

        with mlflow.start_run():
            mlflow.log_params(metrics)
            mlflow.sklearn.log_model(model_name)