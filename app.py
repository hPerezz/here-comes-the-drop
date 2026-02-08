"""Drop Analysis Tool - Streamlit Main Application."""

import os
from pathlib import Path

import streamlit as st

from core.audio_loader import load_audio, load_from_upload
from core.feature_extractor import FeatureExtractor
from core.temporal_features import TemporalFeatureCalculator
from core.score_calculator import (
    ScoreCalculator,
    TensionWeights,
    ImpactWeights,
    StabilityWeights,
)
from core.event_detector import EventDetector, DetectionThresholds
from export.data_exporter import DataExporter
from export.annotation_manager import AnnotationManager, Annotation
from visualization.timeline import TimelineVisualizer
from visualization.audio_player import create_audio_player

# ML Predictor (optional - only if model exists)
try:
    from ml.predictor import DropPredictor, get_prediction_label
    ML_AVAILABLE = True
except ImportError:
    ML_AVAILABLE = False

st.set_page_config(
    page_title="Drop Analysis Tool",
    page_icon="🎵",
    layout="wide",
)

st.title("Drop Analysis Tool")
st.markdown("Analyze electronic music for drops, tension, and impact patterns.")


def init_session_state():
    """Initialize session state variables."""
    defaults = {
        "audio_loaded": False,
        "waveform": None,
        "sr": 44100,
        "features_df": None,
        "scores_df": None,
        "events": None,
        "track_name": None,
        "current_time": 0.0,
        "seek_time": 0.0,
        "annotations": [],
        "audio_bytes": None,
        "audio_format": "mp3",
        "predictor": None,
        "predictions_df": None,
        "use_ml_prediction": False,
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value

    # Load ML predictor if available
    if ML_AVAILABLE and st.session_state.predictor is None:
        predictor = DropPredictor()
        if predictor.is_loaded():
            st.session_state.predictor = predictor


init_session_state()

with st.sidebar:
    st.header("Settings")

    st.subheader("Analysis Parameters")
    hop_length = st.slider(
        "Hop Length",
        min_value=512,
        max_value=4096,
        value=2048,
        step=512,
        help="Frame hop length (~46ms @ 44.1kHz with 2048)",
    )
    window_seconds = st.slider(
        "Temporal Window (seconds)",
        min_value=0.5,
        max_value=3.0,
        value=1.5,
        step=0.25,
        help="Window size for temporal features",
    )

    st.subheader("Tension Score Weights")
    t_rms_slope = st.slider("RMS Slope", 0.0, 1.0, 0.3, 0.05, key="t_rms_slope")
    t_rms_var = st.slider("RMS Variance", 0.0, 1.0, 0.2, 0.05, key="t_rms_var")
    t_flux = st.slider("Spectral Flux", 0.0, 1.0, 0.2, 0.05, key="t_flux")
    t_onset = st.slider("Onset Strength", 0.0, 1.0, 0.2, 0.05, key="t_onset")
    t_bass = st.slider("Bass Stability Penalty", 0.0, 1.0, 0.1, 0.05, key="t_bass")

    st.subheader("Impact Score Weights")
    i_bass = st.slider("Bass Jump", 0.0, 1.0, 0.6, 0.05, key="i_bass")
    i_onset = st.slider("Onset Peak", 0.0, 1.0, 0.4, 0.05, key="i_onset")

    st.subheader("Stability Score Weights")
    s_bass_var = st.slider("Bass Variance (inv)", 0.0, 1.0, 0.6, 0.05, key="s_bass_var")
    s_rhythm = st.slider("Rhythmic Regularity", 0.0, 1.0, 0.4, 0.05, key="s_rhythm")

    st.subheader("Detection Thresholds")
    th_tension = st.slider("High Tension", 0.0, 1.0, 0.7, 0.05, key="th_tension")
    th_impact = st.slider("Impact Event", 0.0, 1.0, 0.8, 0.05, key="th_impact")
    th_drop_tension = st.slider("Drop Tension (prev)", 0.0, 1.0, 0.6, 0.05, key="th_drop_t")
    th_drop_impact = st.slider("Drop Impact", 0.0, 1.0, 0.7, 0.05, key="th_drop_i")
    th_drop_stability = st.slider("Drop Stability (next)", 0.0, 1.0, 0.6, 0.05, key="th_drop_s")

    # ML Prediction section
    st.subheader("ML Prediction")
    if ML_AVAILABLE and st.session_state.predictor is not None:
        st.success("Model loaded")
        st.session_state.use_ml_prediction = st.checkbox(
            "Enable ML predictions",
            value=st.session_state.use_ml_prediction,
            key="ml_toggle",
        )
    else:
        st.warning("No trained model found")
        st.caption("Train a model with: `python -m ml.train_model`")

col1, col2 = st.columns([3, 1])

with col1:
    uploaded_file = st.file_uploader(
        "Upload Audio File",
        type=["wav", "mp3", "flac", "ogg"],
        help="Upload a WAV, MP3, FLAC, or OGG file",
    )

with col2:
    st.write("")
    st.write("")
    analyze_button = st.button("Analyze", type="primary", disabled=not uploaded_file)

if uploaded_file and analyze_button:
    with st.spinner("Loading audio..."):
        waveform, sr = load_from_upload(uploaded_file)
        st.session_state.waveform = waveform
        st.session_state.sr = sr
        st.session_state.track_name = Path(uploaded_file.name).stem
        st.session_state.audio_format = Path(uploaded_file.name).suffix[1:].lower()
        uploaded_file.seek(0)
        st.session_state.audio_bytes = uploaded_file.read()
        uploaded_file.seek(0)

    with st.spinner("Extracting features..."):
        extractor = FeatureExtractor(hop_length=hop_length, sr=sr)
        features_df = extractor.extract(waveform)
        st.session_state.features_df = features_df

    with st.spinner("Calculating temporal features..."):
        temporal_calc = TemporalFeatureCalculator(
            window_seconds=window_seconds, hop_length=hop_length, sr=sr
        )
        features_df = temporal_calc.calculate(features_df)
        st.session_state.features_df = features_df

    with st.spinner("Computing scores..."):
        tension_weights = TensionWeights(
            rms_slope=t_rms_slope,
            rms_variance=t_rms_var,
            flux=t_flux,
            onset=t_onset,
            bass_stability=t_bass,
        )
        impact_weights = ImpactWeights(bass_jump=i_bass, onset_peak=i_onset)
        stability_weights = StabilityWeights(bass_variance=s_bass_var, rhythmic_regularity=s_rhythm)

        score_calc = ScoreCalculator(
            tension_weights=tension_weights,
            impact_weights=impact_weights,
            stability_weights=stability_weights,
        )
        scores_df = score_calc.calculate(features_df)
        st.session_state.scores_df = scores_df

    with st.spinner("Detecting events..."):
        thresholds = DetectionThresholds(
            tension_high=th_tension,
            impact_threshold=th_impact,
            drop_tension_prev=th_drop_tension,
            drop_impact=th_drop_impact,
            drop_stability_next=th_drop_stability,
        )
        detector = EventDetector(thresholds=thresholds)
        events = detector.detect(scores_df)
        st.session_state.events = events

    annotation_manager = AnnotationManager()
    drop_times = [e.start_time for e in events if e.event_type == "drop"]
    st.session_state.annotations = annotation_manager.add_auto_annotations(
        st.session_state.track_name, drop_times
    )

    with st.spinner("Exporting data..."):
        exporter = DataExporter()
        export_paths = exporter.export_all(
            features_df=features_df,
            scores_df=scores_df,
            events=events,
            track_name=st.session_state.track_name,
            sample_rate=sr,
            hop_length=hop_length,
        )

    st.session_state.audio_loaded = True
    st.session_state.seek_time = 0.0
    st.success(f"Analysis complete! Found {len([e for e in events if e.event_type == 'drop'])} drops.")

if st.session_state.audio_loaded:
    st.subheader("Audio Playback")
    st.caption("Click on the timeline below to seek to that position")

    if st.session_state.audio_bytes:
        create_audio_player(
            audio_bytes=st.session_state.audio_bytes,
            audio_format=st.session_state.audio_format,
            seek_time=st.session_state.seek_time,
        )

    # ML Prediction Display
    if st.session_state.use_ml_prediction and st.session_state.predictor is not None:
        predictor = st.session_state.predictor
        features_df = st.session_state.features_df
        scores_df = st.session_state.scores_df
        seek_time = st.session_state.seek_time

        # Find current frame index
        times = scores_df["time"].values
        frame_idx = int((abs(times - seek_time)).argmin())

        # Get prediction
        pred, proba = predictor.predict_frame(features_df, scores_df, frame_idx)
        drop_prob = proba[1] + proba[2] if len(proba) > 2 else proba[1]

        # Display prediction with color coding
        pred_cols = st.columns([1, 2, 1])

        with pred_cols[0]:
            if pred == 2:
                st.error("**DROP!**")
            elif pred == 1:
                st.warning("**PRE-DROP**")
            else:
                st.info("Normal")

        with pred_cols[1]:
            # Progress bar for drop probability
            st.markdown("**Drop Probability**")
            st.progress(float(drop_prob))

        with pred_cols[2]:
            st.metric("Confidence", f"{drop_prob:.0%}")

    st.subheader("Trace Visibility")
    vis_cols = st.columns(10)
    visible_traces = {}

    trace_names = [
        ("Waveform", "waveform"),
        ("RMS", "rms"),
        ("Bass RMS", "bass_rms"),
        ("Centroid", "spectral_centroid"),
        ("Flux", "spectral_flux"),
        ("Onset", "onset_strength"),
        ("Tension", "tension"),
        ("Impact", "impact"),
        ("Stability", "stability"),
        ("ML Pred", "ml_prediction"),
    ]

    defaults = [True, True, True, False, False, False, True, True, True, True]

    for i, (label, key) in enumerate(trace_names):
        with vis_cols[i]:
            visible_traces[key] = st.checkbox(label, value=defaults[i], key=f"vis_{key}")

    st.subheader("Timeline")
    st.caption("Select a point on the chart or drag to select a region to seek")

    # Compute ML predictions if enabled
    ml_predictions = None
    if st.session_state.use_ml_prediction and st.session_state.predictor is not None:
        predictor = st.session_state.predictor
        predictions_df = predictor.predict_all(
            st.session_state.features_df,
            st.session_state.scores_df,
        )
        if not predictions_df.empty:
            # Use drop probability as the prediction line
            if "prob_drop_coming" in predictions_df.columns:
                ml_predictions = predictions_df["prob_drop_coming"].values
            else:
                ml_predictions = (
                    predictions_df["prob_pre_drop"].values +
                    predictions_df["prob_drop"].values
                )

    visualizer = TimelineVisualizer()
    fig = visualizer.create_timeline(
        features_df=st.session_state.features_df,
        scores_df=st.session_state.scores_df,
        events=st.session_state.events,
        waveform=st.session_state.waveform,
        sr=st.session_state.sr,
        visible_traces=visible_traces,
        current_time=st.session_state.seek_time,
        ml_predictions=ml_predictions,
    )

    selection = st.plotly_chart(
        fig,
        use_container_width=True,
        on_select="rerun",
        selection_mode=["points", "box"],
        key="timeline_chart",
    )

    if selection and "selection" in selection:
        sel_data = selection["selection"]
        new_seek_time = None

        if "points" in sel_data and len(sel_data["points"]) > 0:
            clicked_x = sel_data["points"][0].get("x")
            if clicked_x is not None:
                new_seek_time = float(clicked_x)

        if new_seek_time is None and "box" in sel_data and len(sel_data["box"]) > 0:
            box = sel_data["box"][0]
            if "x" in box and len(box["x"]) >= 2:
                new_seek_time = (box["x"][0] + box["x"][1]) / 2

        if new_seek_time is not None and abs(new_seek_time - st.session_state.seek_time) > 0.1:
            st.session_state.seek_time = new_seek_time
            st.rerun()

    max_time = float(st.session_state.scores_df["time"].max())

    st.markdown("**Seek Position**")
    new_seek = st.slider(
        "Drag to seek",
        min_value=0.0,
        max_value=max_time,
        value=st.session_state.seek_time,
        step=0.1,
        format="%.1fs",
        key="seek_slider",
        label_visibility="collapsed",
    )
    if abs(new_seek - st.session_state.seek_time) > 0.05:
        st.session_state.seek_time = new_seek
        st.rerun()

    quick_seek_cols = st.columns([1, 1, 1, 1, 2])
    with quick_seek_cols[0]:
        if st.button("⏮ Start"):
            st.session_state.seek_time = 0.0
            st.rerun()
    with quick_seek_cols[1]:
        if st.button("◀ -10s"):
            st.session_state.seek_time = max(0, st.session_state.seek_time - 10)
            st.rerun()
    with quick_seek_cols[2]:
        if st.button("+10s ▶"):
            st.session_state.seek_time = min(max_time, st.session_state.seek_time + 10)
            st.rerun()
    with quick_seek_cols[3]:
        if st.button("End ⏭"):
            st.session_state.seek_time = max_time - 1
            st.rerun()
    with quick_seek_cols[4]:
        st.write(f"**Current: {visualizer.format_time(st.session_state.seek_time)}**")

    st.subheader("Detected Events")
    st.caption("Click on an event time to seek to that position")
    event_cols = st.columns(3)

    drops = [e for e in st.session_state.events if e.event_type == "drop"]
    tensions = [e for e in st.session_state.events if e.event_type == "high_tension"]
    impacts = [e for e in st.session_state.events if e.event_type == "impact"]

    with event_cols[0]:
        st.metric("Drops", len(drops))
        for idx, e in enumerate(drops):
            if st.button(
                f"🟢 {visualizer.format_time(e.start_time)} - "
                f"{visualizer.format_time(e.end_time)} ({e.confidence:.0%})",
                key=f"drop_{idx}",
            ):
                st.session_state.seek_time = e.start_time
                st.rerun()

    with event_cols[1]:
        st.metric("High Tension Zones", len(tensions))
        for idx, e in enumerate(tensions[:5]):
            if st.button(
                f"🟡 {visualizer.format_time(e.start_time)} - "
                f"{visualizer.format_time(e.end_time)}",
                key=f"tension_{idx}",
            ):
                st.session_state.seek_time = e.start_time
                st.rerun()
        if len(tensions) > 5:
            st.write(f"... and {len(tensions) - 5} more")

    with event_cols[2]:
        st.metric("Impact Events", len(impacts))
        for idx, e in enumerate(impacts[:5]):
            if st.button(
                f"🔴 {visualizer.format_time(e.start_time)}",
                key=f"impact_{idx}",
            ):
                st.session_state.seek_time = e.start_time
                st.rerun()
        if len(impacts) > 5:
            st.write(f"... and {len(impacts) - 5} more")

    st.subheader("Annotations")
    st.markdown("Mark drops manually for ML training data.")

    anno_cols = st.columns([1, 1, 2])

    with anno_cols[0]:
        mark_time = st.number_input(
            "Time (seconds)",
            min_value=0.0,
            max_value=float(st.session_state.scores_df["time"].max()),
            value=st.session_state.seek_time,
            step=0.1,
            key="mark_time",
        )

    with anno_cols[1]:
        st.write("")
        st.write("")
        if st.button("+ Mark Drop"):
            annotation_manager = AnnotationManager()
            st.session_state.annotations = annotation_manager.add_manual_annotation(
                st.session_state.track_name, mark_time
            )
            st.rerun()

        if st.button("- Remove Last"):
            annotation_manager = AnnotationManager()
            st.session_state.annotations = annotation_manager.remove_last_annotation(
                st.session_state.track_name
            )
            st.rerun()

    st.write("**Current Annotations:**")

    annotation_manager = AnnotationManager()
    annotations = annotation_manager.load_annotations(st.session_state.track_name)

    for i, anno in enumerate(annotations):
        anno_col1, anno_col2, anno_col3, anno_col4 = st.columns([2, 0.5, 0.5, 0.5])

        with anno_col1:
            source_icon = "✓" if anno.confirmed or anno.source == "manual" else "○"
            source_label = "manual" if anno.source == "manual" else "auto"
            if st.button(
                f"{source_icon} {visualizer.format_time(anno.time)} ({source_label})",
                key=f"anno_seek_{i}",
            ):
                st.session_state.seek_time = anno.time
                st.rerun()

        if anno.source == "auto" and not anno.confirmed:
            with anno_col2:
                if st.button("✓", key=f"confirm_{i}", help="Confirm"):
                    st.session_state.annotations = annotation_manager.confirm_annotation(
                        st.session_state.track_name, anno.time
                    )
                    st.rerun()

            with anno_col3:
                if st.button("✗", key=f"reject_{i}", help="Reject"):
                    st.session_state.annotations = annotation_manager.reject_annotation(
                        st.session_state.track_name, anno.time
                    )
                    st.rerun()

    if st.button("Export Annotations"):
        annotation_manager = AnnotationManager()
        path = annotation_manager.save_annotations(
            st.session_state.track_name, annotations
        )
        st.success(f"Annotations saved to: {path}")

    st.subheader("Export Files")
    st.markdown("Analysis data has been exported to the `output/` directory:")
    st.code(
        f"""
output/
├── features_{st.session_state.track_name}.json
├── scores_{st.session_state.track_name}.json
└── events_{st.session_state.track_name}.json

annotations/
└── {st.session_state.track_name}_annotations.json
        """
    )

else:
    st.info("Upload an audio file and click 'Analyze' to begin.")

    st.markdown("""
    ### Features
    - **Frame-based feature extraction**: RMS, Bass RMS, Spectral Centroid, Spectral Flux, Onset Strength
    - **Temporal analysis**: Sliding window statistics for slope, variance, and mean
    - **Score calculation**: Tension, Impact, and Stability scores (0-1)
    - **Event detection**: Automatic detection of drops, high tension zones, and impact events
    - **Interactive visualization**: Zoomable timeline with toggleable layers
    - **Click-to-seek**: Click on timeline or events to jump to that position
    - **Manual annotations**: Mark and confirm drops for ML training data
    - **JSON export**: All analysis data exported for further processing
    - **ML Prediction**: Train your own drop detector from annotations

    ### Train Your Own Model
    1. Analyze and annotate several tracks
    2. Run: `python -m ml.train_model`
    3. Enable "ML predictions" in sidebar
    """)
