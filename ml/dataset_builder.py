"""Build training dataset from annotations and features."""

import json
import os
from pathlib import Path
from typing import List, Tuple, Optional

import numpy as np
import pandas as pd


class DatasetBuilder:
    """Build ML training dataset from annotations."""

    def __init__(
        self,
        annotations_dir: str = "annotations",
        output_dir: str = "output",
        lookahead_seconds: float = 2.0,
        lookbehind_seconds: float = 0.5,
    ):
        """
        Initialize dataset builder.

        Args:
            annotations_dir: Directory with annotation JSON files
            output_dir: Directory with feature/score JSON files
            lookahead_seconds: How far before drop to label as "pre-drop"
            lookbehind_seconds: How far after drop start to include
        """
        self.annotations_dir = Path(annotations_dir)
        self.output_dir = Path(output_dir)
        self.lookahead = lookahead_seconds
        self.lookbehind = lookbehind_seconds

    def load_annotations(self, track_name: str) -> List[dict]:
        """Load annotations for a track."""
        path = self.annotations_dir / f"{track_name}_annotations.json"
        if not path.exists():
            return []
        with open(path) as f:
            data = json.load(f)
        return data.get("annotations", [])

    def load_features(self, track_name: str) -> Optional[pd.DataFrame]:
        """Load extracted features for a track."""
        path = self.output_dir / f"features_{track_name}.json"
        if not path.exists():
            return None
        with open(path) as f:
            data = json.load(f)
        return pd.DataFrame(data["frames"])

    def load_scores(self, track_name: str) -> Optional[pd.DataFrame]:
        """Load calculated scores for a track."""
        path = self.output_dir / f"scores_{track_name}.json"
        if not path.exists():
            return None
        with open(path) as f:
            data = json.load(f)
        return pd.DataFrame(data["frames"])

    def create_labels(
        self,
        times: np.ndarray,
        drop_times: List[float],
    ) -> np.ndarray:
        """
        Create frame-level labels.

        Labels:
            0 = normal (no drop nearby)
            1 = pre-drop (drop coming within lookahead seconds)
            2 = drop (at or just after drop start)

        Args:
            times: Array of frame timestamps
            drop_times: List of drop start times

        Returns:
            Array of labels for each frame
        """
        labels = np.zeros(len(times), dtype=int)

        for drop_time in drop_times:
            # Mark pre-drop frames (before the drop)
            pre_drop_mask = (times >= drop_time - self.lookahead) & (times < drop_time)
            labels[pre_drop_mask] = 1

            # Mark drop frames (at and just after drop)
            drop_mask = (times >= drop_time) & (times <= drop_time + self.lookbehind)
            labels[drop_mask] = 2

        return labels

    def build_track_dataset(self, track_name: str) -> Optional[pd.DataFrame]:
        """
        Build dataset for a single track.

        Returns:
            DataFrame with features, scores, and labels
        """
        annotations = self.load_annotations(track_name)
        features_df = self.load_features(track_name)
        scores_df = self.load_scores(track_name)

        if features_df is None or scores_df is None:
            print(f"Missing features/scores for {track_name}")
            return None

        # Get confirmed drop times (manual or confirmed auto)
        drop_times = []
        for ann in annotations:
            if ann.get("type") == "drop_start":
                if ann.get("source") == "manual" or ann.get("confirmed", False):
                    drop_times.append(ann["time"])

        if not drop_times:
            print(f"No confirmed drops for {track_name}")
            return None

        # Merge features and scores
        df = features_df.merge(scores_df, on="time", how="inner")

        # Create labels
        df["label"] = self.create_labels(df["time"].values, drop_times)
        df["track"] = track_name

        return df

    def build_full_dataset(self) -> pd.DataFrame:
        """
        Build dataset from all annotated tracks.

        Returns:
            Combined DataFrame with all tracks
        """
        all_dfs = []

        # Find all annotation files
        if not self.annotations_dir.exists():
            raise ValueError(f"Annotations directory not found: {self.annotations_dir}")

        for ann_file in self.annotations_dir.glob("*_annotations.json"):
            track_name = ann_file.stem.replace("_annotations", "")
            print(f"Processing {track_name}...")

            df = self.build_track_dataset(track_name)
            if df is not None:
                all_dfs.append(df)

        if not all_dfs:
            raise ValueError("No valid training data found")

        combined = pd.concat(all_dfs, ignore_index=True)
        print(f"\nDataset built: {len(combined)} frames from {len(all_dfs)} tracks")
        print(f"Label distribution:\n{combined['label'].value_counts()}")

        return combined

    def save_dataset(self, df: pd.DataFrame, filename: str = "training_data.csv"):
        """Save dataset to CSV."""
        path = self.output_dir / filename
        df.to_csv(path, index=False)
        print(f"Saved to {path}")
        return path


def prepare_features_for_training(
    df: pd.DataFrame,
    include_temporal: bool = True,
    window_size: int = 5,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Prepare feature matrix and labels for training.

    Args:
        df: Dataset DataFrame
        include_temporal: Whether to include rolling window features
        window_size: Number of frames for temporal context

    Returns:
        X (features), y (labels)
    """
    feature_cols = [
        "rms", "bass_rms", "spectral_centroid", "spectral_flux", "onset_strength",
        "tension", "impact", "stability",
    ]

    # Add temporal features if requested
    if include_temporal:
        for col in feature_cols:
            # Rolling mean
            df[f"{col}_mean_{window_size}"] = (
                df.groupby("track")[col]
                .transform(lambda x: x.rolling(window_size, min_periods=1).mean())
            )
            # Rolling std
            df[f"{col}_std_{window_size}"] = (
                df.groupby("track")[col]
                .transform(lambda x: x.rolling(window_size, min_periods=1).std().fillna(0))
            )
            # Difference (derivative approximation)
            df[f"{col}_diff"] = df.groupby("track")[col].diff().fillna(0)

        # Update feature columns
        feature_cols = [c for c in df.columns if c not in ["time", "track", "label"]]

    X = df[feature_cols].values
    y = df["label"].values

    # Handle any NaN values
    X = np.nan_to_num(X, nan=0.0)

    return X, y


if __name__ == "__main__":
    # Example usage
    builder = DatasetBuilder()
    dataset = builder.build_full_dataset()
    builder.save_dataset(dataset)
