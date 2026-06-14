import numpy as np
import mlflow

try:
    from tensorflow import keras
    from tensorflow.keras import layers
    TF_AVAILABLE = True
except ImportError:
    TF_AVAILABLE = False


class LSTMDetector:
    """
    LSTM-based anomaly detector for sequential / time-series data.
    Anomalies are identified when the reconstruction error exceeds a
    learned threshold.  All training hyper-parameters, epoch-level
    metrics, and the trained model are logged to the currently active
    MLflow run.
    """

    def __init__(
            self,
            sequence_length: int = 10,
            n_features: int = 3,
            lstm_units: int = 64,
            epochs: int = 30,
            batch_size: int = 32,
            learning_rate: float = 1e-3,
            threshold_percentile: float = 95.0
    ):
        if not TF_AVAILABLE:
            raise ImportError(
                "TensorFlow is required for LSTMDetector. "
                "Install it with: pip install tensorflow"
            )

        self.sequence_length = sequence_length
        self.n_features = n_features
        self.lstm_units = lstm_units
        self.epochs = epochs
        self.batch_size = batch_size
        self.learning_rate = learning_rate
        self.threshold_percentile = threshold_percentile
        self.threshold = None
        self.history = None
        self.model = self._build_model()

    # ------------------------------------------------------------------
    # Architecture
    # ------------------------------------------------------------------

    def _build_model(self):
        model = keras.Sequential([
            layers.LSTM(
                self.lstm_units,
                input_shape=(self.sequence_length, self.n_features),
                return_sequences=True
            ),
            layers.LSTM(self.lstm_units // 2, return_sequences=False),
            layers.RepeatVector(self.sequence_length),
            layers.LSTM(self.lstm_units // 2, return_sequences=True),
            layers.LSTM(self.lstm_units, return_sequences=True),
            layers.TimeDistributed(
                layers.Dense(self.n_features)
            )
        ])
        model.compile(
            optimizer=keras.optimizers.Adam(learning_rate=self.learning_rate),
            loss="mse"
        )
        return model

    # ------------------------------------------------------------------
    # Training helpers
    # ------------------------------------------------------------------

    def get_params(self) -> dict:
        return {
            "lstm_sequence_length": self.sequence_length,
            "lstm_n_features": self.n_features,
            "lstm_units": self.lstm_units,
            "lstm_epochs": self.epochs,
            "lstm_batch_size": self.batch_size,
            "lstm_learning_rate": self.learning_rate,
            "lstm_threshold_percentile": self.threshold_percentile
        }

    def _create_sequences(self, data: np.ndarray) -> np.ndarray:
        sequences = []
        for i in range(len(data) - self.sequence_length):
            sequences.append(data[i: i + self.sequence_length])
        return np.array(sequences, dtype=np.float32)

    def train(self, X):
        X = np.array(X, dtype=np.float32)
        X_seq = self._create_sequences(X)
        self.history = self.model.fit(
            X_seq, X_seq,
            epochs=self.epochs,
            batch_size=self.batch_size,
            shuffle=False,
            verbose=0
        )

        recon_errors = self._reconstruction_errors(X)
        self.threshold = float(
            np.percentile(recon_errors, self.threshold_percentile)
        )

    def _reconstruction_errors(self, X) -> np.ndarray:
        X = np.array(X, dtype=np.float32)
        X_seq = self._create_sequences(X)
        reconstructed = self.model.predict(X_seq, verbose=0)
        mse = np.mean(np.square(X_seq - reconstructed), axis=(1, 2))
        # Pad to original length
        pad = np.full(self.sequence_length, mse[0])
        return np.concatenate([pad, mse])

    # ------------------------------------------------------------------
    # Inference
    # ------------------------------------------------------------------

    def predict(self, X) -> np.ndarray:
        """Return array of 1 (normal) / -1 (anomaly) labels."""
        errors = self._reconstruction_errors(X)
        return np.where(errors > self.threshold, -1, 1)

    def anomaly_scores(self, X) -> np.ndarray:
        return self._reconstruction_errors(X)

    # ------------------------------------------------------------------
    # MLflow logging
    # ------------------------------------------------------------------

    def log_to_mlflow(self, artifact_path: str = "lstm_detector"):
        """
        Log hyper-parameters, per-epoch training loss, reconstruction
        threshold, and the Keras model to the active MLflow run.
        """
        import mlflow.keras

        mlflow.log_params(self.get_params())
        mlflow.log_metric("lstm_reconstruction_threshold", self.threshold)

        if self.history is not None:
            for step, loss in enumerate(self.history.history["loss"]):
                mlflow.log_metric("lstm_train_loss", loss, step=step)

        mlflow.keras.log_model(self.model, artifact_path)
