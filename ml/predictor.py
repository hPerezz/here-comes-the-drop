"""Real-time drop prediction using trained model."""

import pickle
from pathlib import Path
from typing import Optional, Tuple

import numpy as np
import pandas as pd


class DropPredictor:
    """Predict drops using trained model."""

    def __init__(
        self,
        model_path: str = "models/drop_detector_random_forest.pkl",
        scaler_path: str = "models/scaler.pkl",
        binary: bool = False,
    ):
        """
        Load trained model and scaler.

        Args:
            model_path: Path to trained model pickle
            scaler_path: Path to scaler pickle
            binary: Whether using binary predictor
        """
        self.model = None
        self.scaler = None
        self.binary = binary
        self.window_size = 5  # Must match training

        model_path = Path(model_path)
        scaler_path = Path(scaler_path)

        if binary:
            model_path = model_path.parent / "binary_drop_predictor.pkl"
            scaler_path = scaler_path.parent / "binary_scaler.pkl"

        if model_path.exists() and scaler_path.exists():
            with open(model_path, "rb") as f:
                self.model = pickle.load(f)
            with open(scaler_path, "rb") as f:
                self.scaler = pickle.load(f)
            print(f"Loaded model from {model_path}")
        else:
            print(f"Model not found at {model_path}")

    def is_loaded(self) -> bool:
        """Check if model is loaded."""
        return self.model is not None and self.scaler is not None

    def predict_frame(
        self,
        features_df: pd.DataFrame,
        scores_df: pd.DataFrame,
        frame_idx: int,
    ) -> Tuple[int, np.ndarray]:
        """
        Predict drop probability for a single frame.

        Args:
            features_df: DataFrame with feature columns
            scores_df: DataFrame with score columns
            frame_idx: Index of frame to predict

        Returns:
            (predicted_class, class_probabilities)
        """
        if not self.is_loaded():
            return 0, np.array([1.0, 0.0, 0.0])

        # Get feature window
        start_idx = max(0, frame_idx - self.window_size + 1)
        end_idx = frame_idx + 1

        # Merge features and scores
        df = features_df.iloc[start_idx:end_idx].merge(
            scores_df.iloc[start_idx:end_idx],
            on="time",
            how="inner",
        )

        if len(df) == 0:
            return 0, np.array([1.0, 0.0, 0.0])

        # Build feature vector
        base_features = [
            "rms", "bass_rms", "spectral_centroid", "spectral_flux", "onset_strength",
            "tension", "impact", "stability",
        ]

        # Current values
        current = df.iloc[-1][base_features].values

        # Temporal features (rolling stats over window)
        temporal = []
        for col in base_features:
            vals = df[col].values
            temporal.extend([
                vals.mean(),  # mean
                vals.std() if len(vals) > 1 else 0,  # std
                vals[-1] - vals[0] if len(vals) > 1 else 0,  # diff
            ])

        # Combine
        X = np.concatenate([current, temporal]).reshape(1, -1)
        X = np.nan_to_num(X, nan=0.0)

        # Scale and predict
        X_scaled = self.scaler.transform(X)
        pred = self.model.predict(X_scaled)[0]
        proba = self.model.predict_proba(X_scaled)[0]

        return pred, proba

    def predict_all(
        self,
        features_df: pd.DataFrame,
        scores_df: pd.DataFrame,
    ) -> pd.DataFrame:
        """
        Predict for all frames in track.

        Returns:
            DataFrame with predictions and probabilities
        """
        if not self.is_loaded():
            return pd.DataFrame()

        predictions = []
        probabilities = []

        for i in range(len(features_df)):
            pred, proba = self.predict_frame(features_df, scores_df, i)
            predictions.append(pred)
            probabilities.append(proba)

        result = pd.DataFrame({
            "time": features_df["time"].values,
            "prediction": predictions,
        })

        # Add probability columns
        proba_array = np.array(probabilities)
        if self.binary:
            result["prob_no_drop"] = proba_array[:, 0]
            result["prob_drop_coming"] = proba_array[:, 1]
        else:
            result["prob_normal"] = proba_array[:, 0]
            result["prob_pre_drop"] = proba_array[:, 1]
            result["prob_drop"] = proba_array[:, 2]

        return result

    def get_drop_probability(
        self,
        features_df: pd.DataFrame,
        scores_df: pd.DataFrame,
        frame_idx: int,
    ) -> float:
        """
        Get probability that a drop is coming or happening.

        Args:
            features_df: Feature DataFrame
            scores_df: Score DataFrame
            frame_idx: Current frame index

        Returns:
            Probability (0-1) that drop is imminent
        """
        _, proba = self.predict_frame(features_df, scores_df, frame_idx)

        if self.binary:
            return proba[1]  # prob_drop_coming
        else:
            return proba[1] + proba[2]  # prob_pre_drop + prob_drop


def get_prediction_label(prediction: int, binary: bool = False) -> str:
    """Get human-readable label for prediction."""
    if binary:
        return "DROP COMING!" if prediction == 1 else "Normal"
    else:
        labels = {0: "Normal", 1: "PRE-DROP", 2: "DROP!"}
        return labels.get(prediction, "Unknown")
