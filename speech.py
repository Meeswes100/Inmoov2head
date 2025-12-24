import os
import json
import base64
import time
import threading
import queue
from typing import Optional

import numpy as np
import sounddevice as sd
import websocket

# =======================
# Config
# =======================
MODEL = os.environ.get("OPENAI_REALTIME_MODEL", "gpt-realtime-mini")

SAMPLE_RATE = 24000
CHANNELS = 1
DTYPE = "int16"
CHUNK_MS = 20
CHUNK_SAMPLES = int(SAMPLE_RATE * CHUNK_MS / 1000)

OPENAI_API_KEY = os.environ.get("OPENAI_API_KEY")
if not OPENAI_API_KEY:
    raise RuntimeError("OPENAI_API_KEY missing. Set it in PyCharm Run Config env vars.")

WS_URL = f"wss://api.openai.com/v1/realtime?model={MODEL}"

# If your room/mic is noisy, raise this (e.g. 800–1500)
MIC_RMS_THRESHOLD = int(os.environ.get("MIC_RMS_THRESHOLD", "200"))

# After a commit, don't start another response too quickly
MIN_SECONDS_BETWEEN_COMMITS = 0.1

# After response.done, wait a bit before allowing a new response.create
POST_DONE_COOLDOWN_SEC = 0.15

# If we get "active response" error, retry after a short delay
RETRY_AFTER_ACTIVE_ERROR_SEC = 0.25

# =======================
# State
# =======================
connected = threading.Event()
session_ready = threading.Event()
stop_all = threading.Event()

send_q: "queue.Queue[dict]" = queue.Queue(maxsize=5000)
play_q: "queue.Queue[bytes]" = queue.Queue(maxsize=3000)

last_server_event_type: Optional[str] = None

# response lifecycle
resp_lock = threading.Lock()
_response_active = False
_last_response_done_ts = 0.0

# commit debounce
commit_lock = threading.Lock()
_last_commit_ts = 0.0

# while assistant is actually speaking (based on audio deltas / playback)
assistant_speaking = threading.Event()

# used to schedule a retry response.create
retry_lock = threading.Lock()
_retry_scheduled = False


# =======================
# Helpers
# =======================
def b64encode_bytes(b: bytes) -> str:
    return base64.b64encode(b).decode("ascii")


def set_response_active(val: bool):
    global _response_active
    with resp_lock:
        _response_active = val


def is_response_active() -> bool:
    with resp_lock:
        return _response_active


def mark_response_done():
    global _last_response_done_ts
    with resp_lock:
        _last_response_done_ts = time.time()
        _response_active = False


def post_done_cooldown_ok() -> bool:
    with resp_lock:
        return (time.time() - _last_response_done_ts) >= POST_DONE_COOLDOWN_SEC


def can_fire_commit() -> bool:
    global _last_commit_ts
    now = time.time()
    with commit_lock:
        if now - _last_commit_ts < MIN_SECONDS_BETWEEN_COMMITS:
            return False
        _last_commit_ts = now
        return True


def clear_playback_queue():
    try:
        while True:
            play_q.get_nowait()
    except queue.Empty:
        pass


def safe_put_send(obj: dict):
    if stop_all.is_set():
        return

    # block legacy param
    if obj.get("type") == "response.create":
        resp = obj.get("response", {})
        if "output_modalities" in resp:
            raise RuntimeError("Do not send response.output_modalities; use response.modalities.")

    try:
        send_q.put_nowait(obj)
    except queue.Full:
        pass


def try_create_response():
    """Create a response if it is allowed (no active response, cooldown ok)."""
    if is_response_active():
        return
    if not post_done_cooldown_ok():
        return
    safe_put_send({
        "type": "response.create",
        "response": {"modalities": ["audio", "text"]}
    })


def schedule_retry():
    """Schedule exactly one retry shortly after an active-response error."""
    global _retry_scheduled
    with retry_lock:
        if _retry_scheduled:
            return
        _retry_scheduled = True

    def _worker():
        global _retry_scheduled
        time.sleep(RETRY_AFTER_ACTIVE_ERROR_SEC)
        try_create_response()
        with retry_lock:
            _retry_scheduled = False

    threading.Thread(target=_worker, daemon=True).start()


# =======================
# WebSocket callbacks
# =======================
def on_open(ws):
    print("✅ Connected.")
    connected.set()

    safe_put_send({
        "type": "session.update",
        "session": {
            "instructions": "You are a male assistent robot with a low soothing voice. Your entausiastic and have a bit of a robotic voice",
            "input_audio_format": "pcm16",
            "output_audio_format": "pcm16",
            "modalities": ["audio", "text"],
            "turn_detection": {"type": "server_vad"},
        }
    })


def on_message(ws, message: str):
    global last_server_event_type
    try:
        evt = json.loads(message)
    except Exception:
        return

    t = evt.get("type")
    last_server_event_type = t

    if t in ("session.updated", "input_audio_buffer.committed", "response.created", "response.done", "error"):
        print("EVENT:", t)

    if t == "session.updated":
        session_ready.set()
        return

    # Server VAD committed a user turn
    if t == "input_audio_buffer.committed":
        # Debounce commits (noise / echo can cause many)
        if not can_fire_commit():
            return
        # Try to start a response (guarded)
        try_create_response()
        return

    # Response lifecycle
    if t in ("response.created", "response.in_progress"):
        set_response_active(True)
        return

    if t == "response.done":
        mark_response_done()
        # NOTE: we do NOT clear assistant_speaking here; playback controls that
        return

    # Audio from assistant
    if t in ("response.output_audio.delta", "response.audio.delta"):
        delta_b64 = evt.get("delta")
        if delta_b64:
            assistant_speaking.set()
            try:
                play_q.put_nowait(base64.b64decode(delta_b64))
            except queue.Full:
                pass
        return

    # Errors
    if t == "error":
        err = evt.get("error", {})
        code = err.get("code")
        print("❌ Server error:", json.dumps(evt, indent=2))

        # If server says there's still an active response, retry shortly.
        if code == "conversation_already_has_active_response":
            schedule_retry()
        return


def on_error(ws, error):
    print("❌ WebSocket error:", error)


def on_close(ws, code, msg):
    print("🔌 Closed:", code, msg)
    connected.clear()
    session_ready.clear()
    set_response_active(False)
    assistant_speaking.clear()


# =======================
# Workers
# =======================
def sender_worker(ws):
    while not stop_all.is_set():
        try:
            obj = send_q.get(timeout=0.1)
        except queue.Empty:
            continue

        if obj.get("type") == "response.create":
            print("SENDING response.create:", obj)

        try:
            ws.send(json.dumps(obj))
        except Exception as e:
            print("❌ Send failed:", e)


def playback_worker():
    # When queue drains, clear assistant_speaking after a short tail
    tail_silence_sec = 0.25
    last_write = 0.0

    with sd.RawOutputStream(samplerate=SAMPLE_RATE, channels=CHANNELS, dtype=DTYPE, blocksize=0) as out:
        while not stop_all.is_set():
            try:
                chunk = play_q.get(timeout=0.1)
            except queue.Empty:
                if assistant_speaking.is_set() and (time.time() - last_write) > tail_silence_sec:
                    assistant_speaking.clear()
                continue

            out.write(chunk)
            last_write = time.time()
            assistant_speaking.set()


def mic_stream_worker():
    """
    Continuous stream:
    - If assistant is speaking => send DIGITAL SILENCE (not your mic) to prevent feedback
    - Otherwise send mic audio, with light RMS gate to avoid noise spam
    """
    silence_chunk = (np.zeros(CHUNK_SAMPLES, dtype=np.int16)).tobytes()

    def callback(indata, frames, time_info, status):
        if stop_all.is_set() or not session_ready.is_set():
            return

        if assistant_speaking.is_set():
            # Send silence instead of real mic (prevents talking-to-itself)
            safe_put_send({
                "type": "input_audio_buffer.append",
                "audio": b64encode_bytes(silence_chunk),
            })
            return

        audio_bytes = bytes(indata)
        audio = np.frombuffer(audio_bytes, dtype=np.int16)
        rms = int(np.sqrt(np.mean(audio.astype(np.float32) ** 2)) + 0.5)

        # Light gate: only send if above threshold; reduces noise-triggered commits
        if rms < MIC_RMS_THRESHOLD:
            # send a little silence so server timing stays stable
            safe_put_send({
                "type": "input_audio_buffer.append",
                "audio": b64encode_bytes(silence_chunk),
            })
            return

        safe_put_send({
            "type": "input_audio_buffer.append",
            "audio": b64encode_bytes(audio_bytes),
        })

    with sd.RawInputStream(
        samplerate=SAMPLE_RATE,
        channels=CHANNELS,
        dtype=DTYPE,
        blocksize=CHUNK_SAMPLES,
        callback=callback
    ):
        while not stop_all.is_set():
            time.sleep(0.1)


def run():
    headers = [
        f"Authorization: Bearer {OPENAI_API_KEY}",
        "OpenAI-Beta: realtime=v1",
    ]

    ws = websocket.WebSocketApp(
        WS_URL,
        header=headers,
        on_open=on_open,
        on_message=on_message,
        on_error=on_error,
        on_close=on_close
    )

    t_ws = threading.Thread(target=lambda: ws.run_forever(ping_interval=20, ping_timeout=10), daemon=True)
    t_ws.start()

    print("Waiting for connection...")
    if not connected.wait(timeout=15):
        raise RuntimeError("No connection.")

    threading.Thread(target=lambda: sender_worker(ws), daemon=True).start()
    threading.Thread(target=playback_worker, daemon=True).start()

    print("Waiting for session.updated...")
    if not session_ready.wait(timeout=15):
        raise RuntimeError("No session.updated received. Check errors above.")

    threading.Thread(target=mic_stream_worker, daemon=True).start()

    print("\n🎙️ Started (server VAD).")
    print(f"MIC_RMS_THRESHOLD={MIC_RMS_THRESHOLD} (raise if commits happen while silent)")
    print("While AI speaks, we stream digital silence to prevent feedback.")
    print("Ctrl+C to stop.\n")

    try:
        while True:
            time.sleep(0.5)
    except KeyboardInterrupt:
        print("\nStopping...")
    finally:
        stop_all.set()
        try:
            ws.close()
        except Exception:
            pass


if __name__ == "__main__":
    run()
