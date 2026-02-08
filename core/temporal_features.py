"""Windowed temporal feature calculations."""

import numpy as np
import pandas as pd
from scipy import stats


class TemporalFeatureCalculator:
    """Calculate temporal features using sliding windows."""

    def __init__(
        self,
        window_seconds: float = 1.5,
        hop_length: int = 2048,
        sr: int = 44100,
    ):
        """
        Initialize temporal feature calculator.

        Args:
            window_seconds: Window size in seconds
            hop_length: Hop length used in feature extraction
            sr: Sample rate
        """
        self.window_seconds = window_seconds
        self.hop_length = hop_length
        self.sr = sr
        self.frame_duration = hop_length / sr
        self.window_frames = int(window_seconds / self.frame_duration)

    def calculate(self, features_df: pd.DataFrame) -> pd.DataFrame:
        """
        Calculate temporal features from frame features.

        Args:
            features_df: DataFrame with frame-level features

        Returns:
            DataFrame with added temporal features
        """
        df = features_df.copy()

        df["rms_slope"] = self._calculate_slope(df["rms"].values)
        df["rms_variance"] = self._calculate_variance(df["rms"].values)
        df["flux_variance"] = self._calculate_variance(df["spectral_flux"].values)
        df["bass_mean"] = self._calculate_mean(df["bass_rms"].values)
        df["bass_variance"] = self._calculate_variance(df["bass_rms"].values)

        return df

    def _calculate_slope(self, values: np.ndarray) -> np.ndarray:
        """Calculate linear regression slope in sliding window."""
        n = len(values)
        slopes = np.zeros(n)
        half_window = self.window_frames // 2

        for i in range(n):
            start = max(0, i - half_window)
            end = min(n, i + half_window + 1)
            window = values[start:end]

            if len(window) >= 2:
                x = np.arange(len(window))
                slope, _, _, _, _ = stats.linregress(x, window)
                slopes[i] = slope
            else:
                slopes[i] = 0

        return slopes

    def _calculate_variance(self, values: np.ndarray) -> np.ndarray:
        """Calculate variance in sliding window."""
        n = len(values)
        variances = np.zeros(n)
        half_window = self.window_frames // 2

        for i in range(n):
            start = max(0, i - half_window)
            end = min(n, i + half_window + 1)
            window = values[start:end]
            variances[i] = np.var(window) if len(window) > 1 else 0

        return variances

    def _calculate_mean(self, values: np.ndarray) -> np.ndarray:
        """Calculate mean in sliding window."""
        n = len(values)
        means = np.zeros(n)
        half_window = self.window_frames // 2

        for i in range(n):
            start = max(0, i - half_window)
            end = min(n, i + half_window + 1)
            window = values[start:end]
            means[i] = np.mean(window)

        return means
