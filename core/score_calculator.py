"""Calculate tension, impact, and stability scores."""

from dataclasses import dataclass
from typing import Optional

import numpy as np
import pandas as pd


@dataclass
class TensionWeights:
    """Weights for tension score calculation."""
    rms_slope: float = 0.3
    rms_variance: float = 0.2
    flux: float = 0.2
    onset: float = 0.2
    bass_stability: float = 0.1


@dataclass
class ImpactWeights:
    """Weights for impact score calculation."""
    bass_jump: float = 0.6
    onset_peak: float = 0.4


@dataclass
class StabilityWeights:
    """Weights for stability score calculation."""
    bass_variance: float = 0.6
    rhythmic_regularity: float = 0.4


class ScoreCalculator:
    """Calculate continuous scores for tension, impact, and stability."""

    def __init__(
        self,
        tension_weights: Optional[TensionWeights] = None,
        impact_weights: Optional[ImpactWeights] = None,
        stability_weights: Optional[StabilityWeights] = None,
    ):
        """
        Initialize score calculator.

        Args:
            tension_weights: Weights for tension score
            impact_weights: Weights for impact score
            stability_weights: Weights for stability score
        """
        self.tension_weights = tension_weights or TensionWeights()
        self.impact_weights = impact_weights or ImpactWeights()
        self.stability_weights = stability_weights or StabilityWeights()

    def calculate(self, features_df: pd.DataFrame) -> pd.DataFrame:
        """
        Calculate all scores from features.

        Args:
            features_df: DataFrame with frame and temporal features

        Returns:
            DataFrame with added score columns
        """
        df = features_df.copy()

        df["tension"] = self._calculate_tension(df)
        df["impact"] = self._calculate_impact(df)
        df["stability"] = self._calculate_stability(df)

        return df

    def _normalize_robust(
        self, values: np.ndarray, low_percentile: float = 2, high_percentile: float = 98
    ) -> np.ndarray:
        """Normalize with percentile clipping for robustness."""
        low = np.percentile(values, low_percentile)
        high = np.percentile(values, high_percentile)

        if high - low < 1e-10:
            return np.zeros_like(values)

        normalized = (values - low) / (high - low)
        return np.clip(normalized, 0, 1)

    def _sigmoid(self, x: np.ndarray, k: float = 5.0) -> np.ndarray:
        """Apply sigmoid function centered at 0.5."""
        return 1 / (1 + np.exp(-k * (x - 0.5)))

    def _calculate_tension(self, df: pd.DataFrame) -> np.ndarray:
        """Calculate tension score."""
        w = self.tension_weights

        rms_slope_norm = self._normalize_robust(df["rms_slope"].values)
        rms_variance_norm = self._normalize_robust(df["rms_variance"].values)
        flux_norm = self._normalize_robust(df["spectral_flux"].values)
        onset_norm = self._normalize_robust(df["onset_strength"].values)
        bass_stability = 1 - self._normalize_robust(df["bass_variance"].values)

        raw_tension = (
            w.rms_slope * rms_slope_norm +
            w.rms_variance * rms_variance_norm +
            w.flux * flux_norm +
            w.onset * onset_norm -
            w.bass_stability * bass_stability
        )

        raw_tension = self._normalize_robust(raw_tension)
        return self._sigmoid(raw_tension)

    def _calculate_impact(self, df: pd.DataFrame) -> np.ndarray:
        """Calculate impact score."""
        w = self.impact_weights

        bass_diff = np.diff(df["bass_rms"].values, prepend=df["bass_rms"].values[0])
        bass_jump = np.maximum(bass_diff, 0)
        bass_jump_norm = self._normalize_robust(bass_jump)

        onset_threshold = np.percentile(df["onset_strength"].values, 90)
        onset_peak = np.where(
            df["onset_strength"].values > onset_threshold,
            df["onset_strength"].values,
            0
        )
        onset_peak_norm = self._normalize_robust(onset_peak)

        raw_impact = (
            w.bass_jump * bass_jump_norm +
            w.onset_peak * onset_peak_norm
        )

        return self._sigmoid(raw_impact, k=8.0)

    def _calculate_stability(self, df: pd.DataFrame) -> np.ndarray:
        """Calculate stability score."""
        w = self.stability_weights

        bass_variance_norm = self._normalize_robust(df["bass_variance"].values)
        low_bass_variance = 1 - bass_variance_norm

        rhythmic_regularity = self._calculate_rhythmic_regularity(
            df["onset_strength"].values
        )

        raw_stability = (
            w.bass_variance * low_bass_variance +
            w.rhythmic_regularity * rhythmic_regularity
        )

        return self._sigmoid(raw_stability)

    def _calculate_rhythmic_regularity(
        self, onset_strength: np.ndarray, window_size: int = 64
    ) -> np.ndarray:
        """Calculate rhythmic regularity using autocorrelation."""
        n = len(onset_strength)
        regularity = np.zeros(n)
        half_window = window_size // 2

        for i in range(n):
            start = max(0, i - half_window)
            end = min(n, i + half_window + 1)
            window = onset_strength[start:end]

            if len(window) >= 16:
                window = window - np.mean(window)
                autocorr = np.correlate(window, window, mode="full")
                autocorr = autocorr[len(autocorr) // 2:]

                if autocorr[0] > 0:
                    autocorr = autocorr / autocorr[0]
                    peaks = autocorr[1:len(autocorr) // 2]
                    if len(peaks) > 0:
                        regularity[i] = np.max(peaks)

        return self._normalize_robust(regularity)
