import numpy as np
import mlflow
import mlflow.keras

try:
    from tensorflow import keras
    from tensorflow.keras import layers
    TF_AVAILABLE = True
except ImportError:
    TF_AVAILABLE = False


class AutoencoderDetector:
    """
    Autoencoder-based anomaly detector.
    Reconstruction error is used as the anomaly score.
    All training hyper-parameters and the trained model are logged to
    the currently active MLflow run.
    """

    def __init__(
            self,
            input_dim: int = 3,
            encoding_dim: int = 2,
            epochs: int = 50,
            batch_size: int = 32,
            learning_rate: float = 1e-3,
            threshold_percentile: float = 95.0
    ):
        if not TF_AVAILABLE:
            raise ImportError(
                "TensorFlow is required for AutoencoderDetector. "
                "Install it with: pip install tensorflow"
            )

        self.input_dim = input_dim
        self.encoding_dim = encoding_dim
        self.epochs = epochs
        self.batch_size = batch_size
        self.learning_rate = learning_rate
        self.threshold_percentile = threshold_percentile
        self.threshold = None
        self.model = self._build_model()
        self.history = None

    # ------------------------------------------------------------------
    # Architecture
    # ------------------------------------------------------------------

    def _build_model(self):
        inputs = keras.Input(shape=(self.input_dim,))
        encoded = layers.Dense(self.encoding_dim, activation="relu")(inputs)
        decoded = layers.Dense(self.input_dim, activation="linear")(encoded)
        autoencoder = keras.Model(inputs, decoded)
        autoencoder.compile(
            optimizer=keras.optimizers.Adam(learning_rate=self.learning_rate),
            loss="mse"
        )
        return autoencoder

    # ------------------------------------------------------------------
    # Training
    # ------------------------------------------------------------------

    def get_params(self) -> dict:
        return {
            "ae_input_dim": self.input_dim,
            "ae_encoding_dim": self.encoding_dim,
            "ae_epochs": self.epochs,
            "ae_batch_size": self.batch_size,
            "ae_learning_rate": self.learning_rate,
            "ae_threshold_percentile": self.threshold_percentile
        }

    def train(self, X):
        X = np.array(X, dtype=np.float32)
        self.history = self.model.fit(
            X, X,
            epochs=self.epochs,
            batch_size=self.batch_size,
            shuffle=True,
            verbose=0
        )

        # Set threshold from training reconstruction errors
        recon_errors = self._reconstruction_errors(X)
        self.threshold = float(
            np.percentile(recon_errors, self.threshold_percentile)
        )

    def _reconstruction_errors(self, X) -> np.ndarray:
        X = np.array(X, dtype=np.float32)
        reconstructed = self.model.predict(X, verbose=0)
        return np.mean(np.square(X - reconstructed), axis=1)

    # ------------------------------------------------------------------
    # Inference
    # ------------------------------------------------------------------

    def predict(self, X) -> np.ndarray:
        """Return array of 1 (normal) / -1 (anomaly) labels."""
        errors = self._reconstruction_errors(X)
        return np.where(errors > self.threshold, -1, 1)

    def anomaly_scores(self, X) -> np.ndarray:
        """Return raw reconstruction errors as anomaly scores."""
        return self._reconstruction_errors(X)

    # ------------------------------------------------------------------
    # MLflow logging
    # ------------------------------------------------------------------

    def log_to_mlflow(self, artifact_path: str = "autoencoder"):
        """
        Log hyper-parameters, per-epoch loss, threshold, and the
        trained model to the currently active MLflow run.
        """
        mlflow.log_params(self.get_params())
        mlflow.log_metric("ae_reconstruction_threshold", self.threshold)

        if self.history is not None:
            for step, loss in enumerate(self.history.history["loss"]):
                mlflow.log_metric("ae_train_loss", loss, step=step)

        mlflow.keras.log_model(self.model, artifact_path)
