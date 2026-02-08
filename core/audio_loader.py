"""Audio loading and preprocessing utilities."""

import io
from typing import Tuple

import librosa
import numpy as np


def load_audio(file_path: str, sr: int = 44100) -> Tuple[np.ndarray, int]:
    """
    Load audio file and normalize.

    Args:
        file_path: Path to WAV or MP3 file
        sr: Target sample rate (default 44100)

    Returns:
        Tuple of (audio array, sample rate)
    """
    y, sample_rate = librosa.load(file_path, sr=sr, mono=True)
    y = normalize_audio(y)
    return y, sample_rate


def load_from_upload(uploaded_file, sr: int = 44100) -> Tuple[np.ndarray, int]:
    """
    Load audio from Streamlit uploaded file object.

    Args:
        uploaded_file: Streamlit UploadedFile object
        sr: Target sample rate (default 44100)

    Returns:
        Tuple of (audio array, sample rate)
    """
    audio_bytes = uploaded_file.read()
    y, sample_rate = librosa.load(io.BytesIO(audio_bytes), sr=sr, mono=True)
    y = normalize_audio(y)
    return y, sample_rate


def normalize_audio(y: np.ndarray) -> np.ndarray:
    """
    Normalize audio amplitude to [-1, 1] range.

    Args:
        y: Audio array

    Returns:
        Normalized audio array
    """
    max_val = np.max(np.abs(y))
    if max_val > 0:
        y = y / max_val
    return y
