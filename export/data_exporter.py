"""Export analysis data to JSON files."""

import json
import os
from pathlib import Path
from typing import List

import pandas as pd

from core.event_detector import Event


class DataExporter:
    """Export features, scores, and events to JSON files."""

    def __init__(self, output_dir: str = "output"):
        """
        Initialize data exporter.

        Args:
            output_dir: Directory for output files
        """
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

    def export_features(
        self,
        features_df: pd.DataFrame,
        track_name: str,
        sample_rate: int,
        hop_length: int,
    ) -> str:
        """
        Export frame features to JSON.

        Args:
            features_df: DataFrame with feature columns
            track_name: Name of the audio track
            sample_rate: Audio sample rate
            hop_length: Hop length used in extraction

        Returns:
            Path to exported file
        """
        duration = features_df["time"].max()

        feature_cols = ["time", "rms", "bass_rms", "spectral_centroid",
                       "spectral_flux", "onset_strength"]
        frames = features_df[feature_cols].to_dict(orient="records")

        data = {
            "metadata": {
                "sample_rate": sample_rate,
                "hop_length": hop_length,
                "duration": float(duration),
            },
            "frames": frames,
        }

        file_path = self.output_dir / f"features_{track_name}.json"
        with open(file_path, "w") as f:
            json.dump(data, f, indent=2)

        return str(file_path)

    def export_scores(self, scores_df: pd.DataFrame, track_name: str) -> str:
        """
        Export score data to JSON.

        Args:
            scores_df: DataFrame with score columns
            track_name: Name of the audio track

        Returns:
            Path to exported file
        """
        score_cols = ["time", "tension", "impact", "stability"]
        frames = scores_df[score_cols].to_dict(orient="records")

        data = {"frames": frames}

        file_path = self.output_dir / f"scores_{track_name}.json"
        with open(file_path, "w") as f:
            json.dump(data, f, indent=2)

        return str(file_path)

    def export_events(self, events: List[Event], track_name: str) -> str:
        """
        Export detected events to JSON.

        Args:
            events: List of detected events
            track_name: Name of the audio track

        Returns:
            Path to exported file
        """
        events_data = [
            {
                "type": e.event_type,
                "start": e.start_time,
                "end": e.end_time,
                "confidence": e.confidence,
            }
            for e in events
        ]

        data = {"events": events_data}

        file_path = self.output_dir / f"events_{track_name}.json"
        with open(file_path, "w") as f:
            json.dump(data, f, indent=2)

        return str(file_path)

    def export_all(
        self,
        features_df: pd.DataFrame,
        scores_df: pd.DataFrame,
        events: List[Event],
        track_name: str,
        sample_rate: int,
        hop_length: int,
    ) -> dict:
        """
        Export all analysis data.

        Args:
            features_df: DataFrame with feature columns
            scores_df: DataFrame with score columns
            events: List of detected events
            track_name: Name of the audio track
            sample_rate: Audio sample rate
            hop_length: Hop length used in extraction

        Returns:
            Dictionary with paths to all exported files
        """
        return {
            "features": self.export_features(
                features_df, track_name, sample_rate, hop_length
            ),
            "scores": self.export_scores(scores_df, track_name),
            "events": self.export_events(events, track_name),
        }
