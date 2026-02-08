"""Custom HTML5 audio player with seek functionality."""

import base64
import streamlit.components.v1 as components


def create_audio_player(
    audio_bytes: bytes,
    audio_format: str,
    seek_time: float = 0.0,
) -> None:
    """
    Create an HTML5 audio player with seek capability.

    Args:
        audio_bytes: Audio file bytes
        audio_format: Audio format (mp3, wav, etc.)
        seek_time: Time to seek to in seconds
    """
    audio_b64 = base64.b64encode(audio_bytes).decode()
    audio_url = f"data:audio/{audio_format};base64,{audio_b64}"

    component_id = f"player_{int(seek_time * 1000)}"

    html = f"""
    <!-- Seek: {seek_time} ID: {component_id} -->
    <style>
        .audio-container {{
            background: linear-gradient(135deg, #1a1a2e 0%, #16213e 100%);
            border-radius: 12px;
            padding: 20px;
            margin: 10px 0;
        }}
        .audio-player {{
            width: 100%;
            height: 50px;
            border-radius: 8px;
            outline: none;
        }}
        .audio-player::-webkit-media-controls-panel {{
            background: linear-gradient(135deg, #0f3460 0%, #1a1a2e 100%);
        }}
        .time-display {{
            display: flex;
            justify-content: space-between;
            align-items: center;
            margin-top: 12px;
            font-family: 'Courier New', monospace;
            color: #e94560;
            font-size: 18px;
            font-weight: bold;
        }}
        .current-time {{
            background: rgba(233, 69, 96, 0.1);
            padding: 8px 16px;
            border-radius: 6px;
            border: 1px solid rgba(233, 69, 96, 0.3);
        }}
        .seek-info {{
            color: #94a3b8;
            font-size: 12px;
            margin-top: 8px;
            text-align: center;
        }}
    </style>
    <div class="audio-container">
        <audio id="drop-audio-{component_id}" class="audio-player" controls preload="auto">
            <source src="{audio_url}" type="audio/{audio_format}">
            Your browser does not support the audio element.
        </audio>
        <div class="time-display">
            <span class="current-time" id="time-display-{component_id}">00:00.00</span>
            <span id="duration-display-{component_id}">/ 00:00.00</span>
        </div>
        <div class="seek-info">Click on timeline or events to seek</div>
    </div>
    <script>
        (function() {{
            const audio = document.getElementById('drop-audio-{component_id}');
            const timeDisplay = document.getElementById('time-display-{component_id}');
            const durationDisplay = document.getElementById('duration-display-{component_id}');
            const seekTime = {seek_time};

            function formatTime(seconds) {{
                const mins = Math.floor(seconds / 60);
                const secs = seconds % 60;
                return mins.toString().padStart(2, '0') + ':' + secs.toFixed(2).padStart(5, '0');
            }}

            audio.addEventListener('timeupdate', function() {{
                timeDisplay.textContent = formatTime(audio.currentTime);
            }});

            audio.addEventListener('loadedmetadata', function() {{
                durationDisplay.textContent = '/ ' + formatTime(audio.duration);
                if (seekTime > 0 && seekTime < audio.duration) {{
                    audio.currentTime = seekTime;
                }}
            }});

            audio.addEventListener('canplay', function() {{
                if (seekTime > 0 && Math.abs(audio.currentTime - seekTime) > 0.5) {{
                    audio.currentTime = seekTime;
                    audio.play().catch(e => console.log('Autoplay prevented'));
                }}
            }}, {{ once: true }});

            if (audio.readyState >= 2 && seekTime > 0) {{
                audio.currentTime = seekTime;
                audio.play().catch(e => console.log('Autoplay prevented'));
            }}
        }})();
    </script>
    """

    components.html(html, height=150)
