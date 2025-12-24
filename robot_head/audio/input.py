import base64
import time

import numpy as np
import sounddevice as sd

from robot_head import settings
from robot_head.realtime_client import safe_put_send
from robot_head.state import RuntimeState


def b64encode_bytes(data: bytes) -> str:
    return base64.b64encode(data).decode("ascii")


def _enqueue_audio_chunk(send_q, state: RuntimeState, audio_bytes: bytes) -> None:
    safe_put_send(state, send_q, {
        "type": "input_audio_buffer.append",
        "audio": b64encode_bytes(audio_bytes),
    })


def mic_stream_worker(send_q, state: RuntimeState) -> None:
    """
    Continuous stream:
    - If assistant is speaking => send DIGITAL SILENCE (not your mic) to prevent feedback
    - Otherwise send mic audio, with light RMS gate to avoid noise spam
    """
    silence_chunk = (np.zeros(settings.CHUNK_SAMPLES, dtype=np.int16)).tobytes()

    def callback(indata, frames, time_info, status):
        if state.stop_all.is_set() or not state.session_ready.is_set():
            return

        if state.assistant_speaking.is_set():
            # Send silence instead of real mic (prevents talking-to-itself)
            _enqueue_audio_chunk(send_q, state, silence_chunk)
            return

        audio_bytes = bytes(indata)
        audio = np.frombuffer(audio_bytes, dtype=np.int16)
        rms = int(np.sqrt(np.mean(audio.astype(np.float32) ** 2)) + 0.5)

        # Light gate: only send if above threshold; reduces noise-triggered commits
        if rms < settings.MIC_RMS_THRESHOLD:
            # send a little silence so server timing stays stable
            _enqueue_audio_chunk(send_q, state, silence_chunk)
            return

        _enqueue_audio_chunk(send_q, state, audio_bytes)

    with sd.RawInputStream(
        samplerate=settings.SAMPLE_RATE,
        channels=settings.CHANNELS,
        dtype=settings.DTYPE,
        blocksize=settings.CHUNK_SAMPLES,
        callback=callback
    ):
        while not state.stop_all.is_set():
            time.sleep(0.1)

