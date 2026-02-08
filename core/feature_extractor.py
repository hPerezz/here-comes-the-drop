"""Frame-based audio feature extraction."""

from typing import Optional

import librosa
import numpy as np
import pandas as pd
from scipy.signal import butter, sosfilt


class FeatureExtractor:
    """Extract audio features frame-by-frame."""

    def __init__(
        self,
        hop_length: int = 2048,
        n_fft: int = 4096,
        sr: int = 44100,
    ):
        """
        Initialize feature extractor.

        Args:
            hop_length: Hop length in samples (~46ms @ 44.1kHz)
            n_fft: FFT window size for spectral resolution
            sr: Sample rate
        """
        self.hop_length = hop_length
        self.n_fft = n_fft
        self.sr = sr

    def extract(self, y: np.ndarray) -> pd.DataFrame:
        """
        Extract all features from audio signal.

        Args:
            y: Audio time series

        Returns:
            DataFrame with columns: time, rms, bass_rms, spectral_centroid,
                                   spectral_flux, onset_strength
        """
        n_frames = 1 + len(y) // self.hop_length
        times = librosa.times_like(
            np.zeros(n_frames), sr=self.sr, hop_length=self.hop_length
        )

        rms = self._extract_rms(y)
        bass_rms = self._extract_bass_rms(y)
        spectral_centroid = self._extract_spectral_centroid(y)
        spectral_flux = self._extract_spectral_flux(y)
        onset_strength = self._extract_onset_strength(y)

        min_len = min(
            len(times),
            len(rms),
            len(bass_rms),
            len(spectral_centroid),
            len(spectral_flux),
            len(onset_strength),
        )

        return pd.DataFrame({
            "time": times[:min_len],
            "rms": rms[:min_len],
            "bass_rms": bass_rms[:min_len],
            "spectral_centroid": spectral_centroid[:min_len],
            "spectral_flux": spectral_flux[:min_len],
            "onset_strength": onset_strength[:min_len],
        })

    def _extract_rms(self, y: np.ndarray) -> np.ndarray:
        """Extract RMS energy."""
        rms = librosa.feature.rms(
            y=y, frame_length=self.n_fft, hop_length=self.hop_length
        )
        return rms.flatten()

    def _extract_bass_rms(
        self, y: np.ndarray, low_freq: float = 40.0, high_freq: float = 120.0
    ) -> np.ndarray:
        """Extract bass energy using Butterworth bandpass filter."""
        sos = butter(
            4, [low_freq, high_freq], btype="band", fs=self.sr, output="sos"
        )
        y_bass = sosfilt(sos, y)
        bass_rms = librosa.feature.rms(
            y=y_bass, frame_length=self.n_fft, hop_length=self.hop_length
        )
        return bass_rms.flatten()

    def _extract_spectral_centroid(self, y: np.ndarray) -> np.ndarray:
        """Extract spectral centroid (brightness)."""
        centroid = librosa.feature.spectral_centroid(
            y=y, sr=self.sr, n_fft=self.n_fft, hop_length=self.hop_length
        )
        return centroid.flatten()

    def _extract_spectral_flux(self, y: np.ndarray) -> np.ndarray:
        """Extract spectral flux (instability)."""
        S = np.abs(
            librosa.stft(y, n_fft=self.n_fft, hop_length=self.hop_length)
        )
        diff = np.diff(S, axis=1, prepend=S[:, :1])
        flux = np.linalg.norm(diff, axis=0)
        return flux

    def _extract_onset_strength(self, y: np.ndarray) -> np.ndarray:
        """Extract onset strength envelope."""
        onset_env = librosa.onset.onset_strength(
            y=y, sr=self.sr, hop_length=self.hop_length
        )
        return onset_env
