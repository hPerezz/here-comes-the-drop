"""Automatic event detection for drops and tension zones."""

from dataclasses import dataclass
from typing import List, Optional

import numpy as np
import pandas as pd


@dataclass
class Event:
    """Detected event in the audio."""
    start_time: float
    end_time: float
    event_type: str
    confidence: float


@dataclass
class DetectionThresholds:
    """Thresholds for event detection."""
    tension_high: float = 0.7
    tension_min_duration: float = 2.0
    impact_threshold: float = 0.8
    drop_tension_prev: float = 0.6
    drop_impact: float = 0.7
    drop_stability_next: float = 0.6


class EventDetector:
    """Detect musical events from scores."""

    def __init__(self, thresholds: Optional[DetectionThresholds] = None):
        """
        Initialize event detector.

        Args:
            thresholds: Detection thresholds
        """
        self.thresholds = thresholds or DetectionThresholds()

    def detect(self, scores_df: pd.DataFrame) -> List[Event]:
        """
        Detect all events from score data.

        Args:
            scores_df: DataFrame with time, tension, impact, stability columns

        Returns:
            List of detected events
        """
        events = []

        tension_zones = self._detect_high_tension_zones(scores_df)
        events.extend(tension_zones)

        impact_events = self._detect_impact_events(scores_df)
        events.extend(impact_events)

        drops = self._detect_drops(scores_df)
        events.extend(drops)

        events.sort(key=lambda e: e.start_time)
        return events

    def _detect_high_tension_zones(self, df: pd.DataFrame) -> List[Event]:
        """Detect zones where tension exceeds threshold for minimum duration."""
        events = []
        times = df["time"].values
        tension = df["tension"].values
        th = self.thresholds

        in_zone = False
        zone_start = 0.0

        for i, t in enumerate(tension):
            if t > th.tension_high and not in_zone:
                in_zone = True
                zone_start = times[i]
            elif t <= th.tension_high and in_zone:
                in_zone = False
                zone_end = times[i]
                duration = zone_end - zone_start

                if duration >= th.tension_min_duration:
                    confidence = min(1.0, duration / 5.0)
                    events.append(Event(
                        start_time=zone_start,
                        end_time=zone_end,
                        event_type="high_tension",
                        confidence=confidence,
                    ))

        if in_zone:
            zone_end = times[-1]
            duration = zone_end - zone_start
            if duration >= th.tension_min_duration:
                confidence = min(1.0, duration / 5.0)
                events.append(Event(
                    start_time=zone_start,
                    end_time=zone_end,
                    event_type="high_tension",
                    confidence=confidence,
                ))

        return events

    def _detect_impact_events(self, df: pd.DataFrame) -> List[Event]:
        """Detect impact peaks above threshold."""
        events = []
        times = df["time"].values
        impact = df["impact"].values
        th = self.thresholds

        for i in range(1, len(impact) - 1):
            if impact[i] > th.impact_threshold:
                if impact[i] > impact[i - 1] and impact[i] >= impact[i + 1]:
                    events.append(Event(
                        start_time=times[i],
                        end_time=times[i],
                        event_type="impact",
                        confidence=float(impact[i]),
                    ))

        return events

    def _detect_drops(self, df: pd.DataFrame) -> List[Event]:
        """
        Detect confirmed drops based on pattern:
        - High tension before
        - High impact at transition
        - High stability after
        """
        events = []
        times = df["time"].values
        tension = df["tension"].values
        impact = df["impact"].values
        stability = df["stability"].values
        th = self.thresholds

        window_frames = 32

        for i in range(window_frames, len(times) - window_frames):
            if impact[i] <= th.drop_impact:
                continue
            if not (impact[i] > impact[i - 1] and impact[i] >= impact[i + 1]):
                continue

            tension_prev = np.mean(tension[max(0, i - window_frames):i])
            stability_next = np.mean(stability[i:min(len(stability), i + window_frames)])

            if tension_prev > th.drop_tension_prev and stability_next > th.drop_stability_next:
                confidence = (
                    0.4 * (tension_prev - th.drop_tension_prev) / (1 - th.drop_tension_prev) +
                    0.3 * (impact[i] - th.drop_impact) / (1 - th.drop_impact) +
                    0.3 * (stability_next - th.drop_stability_next) / (1 - th.drop_stability_next)
                )
                confidence = min(1.0, max(0.0, confidence))

                drop_end = self._find_drop_end(stability, i, th.drop_stability_next)
                drop_end_time = times[min(drop_end, len(times) - 1)]

                events.append(Event(
                    start_time=times[i],
                    end_time=drop_end_time,
                    event_type="drop",
                    confidence=confidence,
                ))

        return self._merge_nearby_drops(events, min_gap=2.0)

    def _find_drop_end(
        self, stability: np.ndarray, start_idx: int, threshold: float
    ) -> int:
        """Find where stability drops below threshold after a drop."""
        for i in range(start_idx, len(stability)):
            if stability[i] < threshold * 0.8:
                return i
        return len(stability) - 1

    def _merge_nearby_drops(self, events: List[Event], min_gap: float) -> List[Event]:
        """Merge drops that are very close together."""
        if len(events) <= 1:
            return events

        merged = [events[0]]
        for event in events[1:]:
            if event.start_time - merged[-1].end_time < min_gap:
                merged[-1].end_time = max(merged[-1].end_time, event.end_time)
                merged[-1].confidence = max(merged[-1].confidence, event.confidence)
            else:
                merged.append(event)

        return merged
