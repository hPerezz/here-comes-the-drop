"""Plotly-based timeline visualization components."""

from typing import Dict, List, Optional

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from core.event_detector import Event


class TimelineVisualizer:
    """Create interactive timeline visualizations with Plotly."""

    COLORS = {
        "waveform": "rgba(100, 100, 100, 0.5)",
        "rms": "#1f77b4",
        "bass_rms": "#ff7f0e",
        "spectral_centroid": "#2ca02c",
        "spectral_flux": "#d62728",
        "onset_strength": "#9467bd",
        "tension": "#e377c2",
        "impact": "#ff0000",
        "stability": "#17becf",
        "high_tension": "rgba(255, 255, 0, 0.3)",
        "impact_event": "rgba(255, 0, 0, 0.7)",
        "drop": "rgba(0, 255, 0, 0.3)",
        "ml_prediction": "#ff00ff",
    }

    def __init__(self):
        """Initialize timeline visualizer."""
        pass

    def create_timeline(
        self,
        features_df: pd.DataFrame,
        scores_df: pd.DataFrame,
        events: List[Event],
        waveform: Optional[np.ndarray] = None,
        sr: int = 44100,
        visible_traces: Optional[Dict[str, bool]] = None,
        current_time: float = 0.0,
        ml_predictions: Optional[np.ndarray] = None,
    ) -> go.Figure:
        """
        Create full interactive timeline figure.

        Args:
            features_df: DataFrame with feature columns
            scores_df: DataFrame with score columns
            events: List of detected events
            waveform: Audio waveform array (optional)
            sr: Sample rate
            visible_traces: Dictionary of trace visibility
            current_time: Current playback position for playhead

        Returns:
            Plotly Figure object
        """
        default_visible = {
            "waveform": True,
            "rms": True,
            "bass_rms": True,
            "spectral_centroid": False,
            "spectral_flux": False,
            "onset_strength": False,
            "tension": True,
            "impact": True,
            "stability": True,
            "ml_prediction": True,
        }

        if visible_traces:
            default_visible.update(visible_traces)

        fig = make_subplots(
            rows=3,
            cols=1,
            shared_xaxes=True,
            vertical_spacing=0.05,
            row_heights=[0.3, 0.35, 0.35],
            subplot_titles=("Waveform & Energy", "Spectral Features", "Scores"),
        )

        times = scores_df["time"].values

        if waveform is not None:
            waveform_times = np.linspace(0, len(waveform) / sr, len(waveform))
            step = max(1, len(waveform) // 10000)
            fig.add_trace(
                go.Scatter(
                    x=waveform_times[::step],
                    y=waveform[::step],
                    mode="lines",
                    name="Waveform",
                    line=dict(color=self.COLORS["waveform"], width=0.5),
                    visible=True if default_visible["waveform"] else "legendonly",
                ),
                row=1,
                col=1,
            )

        fig.add_trace(
            go.Scatter(
                x=times,
                y=features_df["rms"].values,
                mode="lines",
                name="RMS",
                line=dict(color=self.COLORS["rms"], width=2),
                visible=True if default_visible["rms"] else "legendonly",
            ),
            row=1,
            col=1,
        )

        fig.add_trace(
            go.Scatter(
                x=times,
                y=features_df["bass_rms"].values,
                mode="lines",
                name="Bass RMS",
                line=dict(color=self.COLORS["bass_rms"], width=2),
                visible=True if default_visible["bass_rms"] else "legendonly",
            ),
            row=1,
            col=1,
        )

        centroid_norm = features_df["spectral_centroid"].values
        centroid_norm = (centroid_norm - centroid_norm.min()) / (
            centroid_norm.max() - centroid_norm.min() + 1e-10
        )
        fig.add_trace(
            go.Scatter(
                x=times,
                y=centroid_norm,
                mode="lines",
                name="Spectral Centroid",
                line=dict(color=self.COLORS["spectral_centroid"], width=1.5),
                visible=True if default_visible["spectral_centroid"] else "legendonly",
            ),
            row=2,
            col=1,
        )

        flux_norm = features_df["spectral_flux"].values
        flux_norm = (flux_norm - flux_norm.min()) / (
            flux_norm.max() - flux_norm.min() + 1e-10
        )
        fig.add_trace(
            go.Scatter(
                x=times,
                y=flux_norm,
                mode="lines",
                name="Spectral Flux",
                line=dict(color=self.COLORS["spectral_flux"], width=1.5),
                visible=True if default_visible["spectral_flux"] else "legendonly",
            ),
            row=2,
            col=1,
        )

        onset_norm = features_df["onset_strength"].values
        onset_norm = (onset_norm - onset_norm.min()) / (
            onset_norm.max() - onset_norm.min() + 1e-10
        )
        fig.add_trace(
            go.Scatter(
                x=times,
                y=onset_norm,
                mode="lines",
                name="Onset Strength",
                line=dict(color=self.COLORS["onset_strength"], width=1.5),
                visible=True if default_visible["onset_strength"] else "legendonly",
            ),
            row=2,
            col=1,
        )

        fig.add_trace(
            go.Scatter(
                x=times,
                y=scores_df["tension"].values,
                mode="lines",
                name="Tension",
                line=dict(color=self.COLORS["tension"], width=2),
                visible=True if default_visible["tension"] else "legendonly",
            ),
            row=3,
            col=1,
        )

        fig.add_trace(
            go.Scatter(
                x=times,
                y=scores_df["impact"].values,
                mode="lines",
                name="Impact",
                line=dict(color=self.COLORS["impact"], width=2),
                visible=True if default_visible["impact"] else "legendonly",
            ),
            row=3,
            col=1,
        )

        fig.add_trace(
            go.Scatter(
                x=times,
                y=scores_df["stability"].values,
                mode="lines",
                name="Stability",
                line=dict(color=self.COLORS["stability"], width=2),
                visible=True if default_visible["stability"] else "legendonly",
            ),
            row=3,
            col=1,
        )

        # ML Prediction trace
        if ml_predictions is not None:
            fig.add_trace(
                go.Scatter(
                    x=times,
                    y=ml_predictions,
                    mode="lines",
                    name="ML Prediction",
                    line=dict(color=self.COLORS["ml_prediction"], width=2, dash="dot"),
                    visible=True if default_visible["ml_prediction"] else "legendonly",
                    fill="tozeroy",
                    fillcolor="rgba(255, 0, 255, 0.1)",
                ),
                row=3,
                col=1,
            )

        max_time = times.max()
        click_times = np.linspace(0, max_time, 300)
        y_positions_row1 = np.linspace(-0.5, 0.5, len(click_times))
        y_positions_row2 = np.linspace(0, 1, len(click_times))
        y_positions_row3 = np.linspace(0, 1, len(click_times))

        y_by_row = {1: y_positions_row1, 2: y_positions_row2, 3: y_positions_row3}

        for row in [1, 2, 3]:
            fig.add_trace(
                go.Scatter(
                    x=click_times,
                    y=y_by_row[row],
                    mode="markers",
                    marker=dict(size=30, opacity=0),
                    name="Click to seek",
                    showlegend=False,
                    hovertemplate="%{x:.2f}s<extra>Click to seek</extra>",
                ),
                row=row,
                col=1,
            )

        self._add_event_markers(fig, events, times.max())

        if current_time > 0:
            for row in [1, 2, 3]:
                fig.add_vline(
                    x=current_time,
                    line_dash="solid",
                    line_color="#ff4444",
                    line_width=2,
                    row=row,
                    col=1,
                    annotation_text=f"  {self.format_time(current_time)}",
                    annotation_position="top right",
                    annotation_font_size=10,
                    annotation_font_color="#ff4444",
                )

        fig.update_layout(
            height=700,
            showlegend=True,
            legend=dict(
                orientation="h",
                yanchor="bottom",
                y=1.02,
                xanchor="center",
                x=0.5,
            ),
            hovermode="x unified",
            xaxis3=dict(
                rangeslider=dict(visible=True, thickness=0.05),
                title="Time (seconds)",
            ),
        )

        fig.update_yaxes(title_text="Amplitude", row=1, col=1)
        fig.update_yaxes(title_text="Normalized", row=2, col=1)
        fig.update_yaxes(title_text="Score (0-1)", row=3, col=1)

        return fig

    def _add_event_markers(
        self, fig: go.Figure, events: List[Event], max_time: float
    ) -> None:
        """Add event markers to figure."""
        for event in events:
            if event.event_type == "high_tension":
                for row in [1, 2, 3]:
                    fig.add_vrect(
                        x0=event.start_time,
                        x1=event.end_time,
                        fillcolor=self.COLORS["high_tension"],
                        layer="below",
                        line_width=0,
                        row=row,
                        col=1,
                    )

            elif event.event_type == "drop":
                for row in [1, 2, 3]:
                    fig.add_vrect(
                        x0=event.start_time,
                        x1=event.end_time,
                        fillcolor=self.COLORS["drop"],
                        layer="below",
                        line_width=0,
                        row=row,
                        col=1,
                    )

                fig.add_annotation(
                    x=event.start_time,
                    y=1.05,
                    yref="paper",
                    text=f"DROP ({event.confidence:.0%})",
                    showarrow=True,
                    arrowhead=2,
                    arrowsize=1,
                    arrowwidth=2,
                    arrowcolor="#00aa00",
                    font=dict(color="#00aa00", size=10),
                    ax=0,
                    ay=-30,
                )

            elif event.event_type == "impact":
                fig.add_vline(
                    x=event.start_time,
                    line_dash="dash",
                    line_color=self.COLORS["impact_event"],
                    line_width=1,
                    row=3,
                    col=1,
                )

    def create_simple_waveform(
        self, waveform: np.ndarray, sr: int, current_time: float = 0
    ) -> go.Figure:
        """
        Create simple waveform display with playhead.

        Args:
            waveform: Audio waveform array
            sr: Sample rate
            current_time: Current playback position

        Returns:
            Plotly Figure object
        """
        times = np.linspace(0, len(waveform) / sr, len(waveform))
        step = max(1, len(waveform) // 5000)

        fig = go.Figure()

        fig.add_trace(
            go.Scatter(
                x=times[::step],
                y=waveform[::step],
                mode="lines",
                name="Waveform",
                line=dict(color=self.COLORS["waveform"], width=0.5),
                fill="tozeroy",
            )
        )

        fig.add_vline(
            x=current_time,
            line_dash="solid",
            line_color="red",
            line_width=2,
        )

        fig.update_layout(
            height=150,
            margin=dict(l=50, r=20, t=20, b=40),
            showlegend=False,
            xaxis_title="Time (seconds)",
            yaxis_title="Amplitude",
        )

        return fig

    def format_time(self, seconds: float) -> str:
        """Format seconds as MM:SS.ms."""
        minutes = int(seconds // 60)
        secs = seconds % 60
        return f"{minutes:02d}:{secs:05.2f}"
