"""Manage manual annotations for ML training data."""

import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional


@dataclass
class Annotation:
    """A single annotation entry."""
    time: float
    annotation_type: str
    source: str
    confirmed: bool = False


class AnnotationManager:
    """Manage manual and automatic annotations."""

    def __init__(self, annotations_dir: str = "annotations"):
        """
        Initialize annotation manager.

        Args:
            annotations_dir: Directory for annotation files
        """
        self.annotations_dir = Path(annotations_dir)
        self.annotations_dir.mkdir(parents=True, exist_ok=True)

    def get_annotation_path(self, track_name: str) -> Path:
        """Get path for track's annotation file."""
        return self.annotations_dir / f"{track_name}_annotations.json"

    def load_annotations(self, track_name: str) -> List[Annotation]:
        """
        Load annotations for a track.

        Args:
            track_name: Name of the audio track

        Returns:
            List of annotations
        """
        file_path = self.get_annotation_path(track_name)

        if not file_path.exists():
            return []

        with open(file_path, "r") as f:
            data = json.load(f)

        return [
            Annotation(
                time=a["time"],
                annotation_type=a["type"],
                source=a["source"],
                confirmed=a.get("confirmed", False),
            )
            for a in data.get("annotations", [])
        ]

    def save_annotations(
        self, track_name: str, annotations: List[Annotation]
    ) -> str:
        """
        Save annotations for a track.

        Args:
            track_name: Name of the audio track
            annotations: List of annotations

        Returns:
            Path to saved file
        """
        file_path = self.get_annotation_path(track_name)

        data = {
            "track": track_name,
            "annotations": [
                {
                    "time": a.time,
                    "type": a.annotation_type,
                    "source": a.source,
                    "confirmed": a.confirmed,
                }
                for a in annotations
            ],
        }

        with open(file_path, "w") as f:
            json.dump(data, f, indent=2)

        return str(file_path)

    def add_manual_annotation(
        self, track_name: str, time: float, annotation_type: str = "drop_start"
    ) -> List[Annotation]:
        """
        Add a manual annotation.

        Args:
            track_name: Name of the audio track
            time: Timestamp of annotation
            annotation_type: Type of annotation

        Returns:
            Updated list of annotations
        """
        annotations = self.load_annotations(track_name)
        annotations.append(Annotation(
            time=time,
            annotation_type=annotation_type,
            source="manual",
            confirmed=True,
        ))
        annotations.sort(key=lambda a: a.time)
        self.save_annotations(track_name, annotations)
        return annotations

    def add_auto_annotations(
        self, track_name: str, times: List[float], annotation_type: str = "drop_start"
    ) -> List[Annotation]:
        """
        Add automatic annotations (unconfirmed).

        Args:
            track_name: Name of the audio track
            times: List of timestamps
            annotation_type: Type of annotation

        Returns:
            Updated list of annotations
        """
        annotations = self.load_annotations(track_name)

        for time in times:
            if not any(abs(a.time - time) < 0.5 for a in annotations):
                annotations.append(Annotation(
                    time=time,
                    annotation_type=annotation_type,
                    source="auto",
                    confirmed=False,
                ))

        annotations.sort(key=lambda a: a.time)
        self.save_annotations(track_name, annotations)
        return annotations

    def confirm_annotation(
        self, track_name: str, time: float, tolerance: float = 0.5
    ) -> List[Annotation]:
        """
        Confirm an automatic annotation.

        Args:
            track_name: Name of the audio track
            time: Timestamp to confirm
            tolerance: Time tolerance for matching

        Returns:
            Updated list of annotations
        """
        annotations = self.load_annotations(track_name)

        for a in annotations:
            if abs(a.time - time) < tolerance and a.source == "auto":
                a.confirmed = True
                break

        self.save_annotations(track_name, annotations)
        return annotations

    def reject_annotation(
        self, track_name: str, time: float, tolerance: float = 0.5
    ) -> List[Annotation]:
        """
        Remove an annotation.

        Args:
            track_name: Name of the audio track
            time: Timestamp to remove
            tolerance: Time tolerance for matching

        Returns:
            Updated list of annotations
        """
        annotations = self.load_annotations(track_name)
        annotations = [a for a in annotations if abs(a.time - time) >= tolerance]
        self.save_annotations(track_name, annotations)
        return annotations

    def remove_last_annotation(self, track_name: str) -> List[Annotation]:
        """
        Remove the last annotation.

        Args:
            track_name: Name of the audio track

        Returns:
            Updated list of annotations
        """
        annotations = self.load_annotations(track_name)

        if annotations:
            annotations.pop()
            self.save_annotations(track_name, annotations)

        return annotations

    def get_confirmed_drops(self, track_name: str) -> List[float]:
        """
        Get all confirmed drop times for ML training.

        Args:
            track_name: Name of the audio track

        Returns:
            List of confirmed drop timestamps
        """
        annotations = self.load_annotations(track_name)
        return [
            a.time for a in annotations
            if a.annotation_type == "drop_start" and (a.confirmed or a.source == "manual")
        ]
