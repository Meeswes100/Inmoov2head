import base64
import json
import threading
import time
from typing import Optional

import websocket

from robot_head import settings
from robot_head.state import RuntimeState


def b64encode_bytes(data: bytes) -> str:
    return base64.b64encode(data).decode("ascii")


def safe_put_send(state: RuntimeState, send_q, obj: dict) -> None:
    if state.stop_all.is_set():
        return

    # block legacy param
    if obj.get("type") == "response.create":
        resp = obj.get("response", {})
        if "output_modalities" in resp:
            raise RuntimeError("Do not send response.output_modalities; use response.modalities.")

    try:
        send_q.put_nowait(obj)
    except Exception:
        # drop on full/other queue errors
        pass


def try_create_response(state: RuntimeState, send_q) -> None:
    if state.is_response_active():
        return
    if not state.post_done_cooldown_ok():
        return
    safe_put_send(state, send_q, {
        "type": "response.create",
        "response": {"modalities": ["audio", "text"]},
    })


def schedule_retry(state: RuntimeState, send_q) -> None:
    if not state.try_schedule_retry():
        return

    def _worker():
        time.sleep(settings.RETRY_AFTER_ACTIVE_ERROR_SEC)
        try_create_response(state, send_q)
        state.clear_retry()

    threading.Thread(target=_worker, daemon=True).start()


def on_open(ws, state: RuntimeState, send_q) -> None:
    print("✅ Connected.")
    state.connected.set()

    safe_put_send(state, send_q, {
        "type": "session.update",
        "session": {
            "instructions": settings.INSTRUCTIONS,
            "input_audio_format": "pcm16",
            "output_audio_format": "pcm16",
            "modalities": ["audio", "text"],
            "turn_detection": {"type": "server_vad"},
        }
    })


def on_message(ws, message: str, state: RuntimeState, send_q, play_q) -> None:
    try:
        evt = json.loads(message)
    except Exception:
        return

    t: Optional[str] = evt.get("type")
    state.set_last_server_event_type(t)

    if t in ("session.updated", "input_audio_buffer.committed", "response.created", "response.done", "error"):
        print("EVENT:", t)

    if t == "session.updated":
        state.session_ready.set()
        return

    # Server VAD committed a user turn
    if t == "input_audio_buffer.committed":
        # Debounce commits (noise / echo can cause many)
        if not state.can_fire_commit():
            return
        # Try to start a response (guarded)
        try_create_response(state, send_q)
        return

    # Response lifecycle
    if t in ("response.created", "response.in_progress"):
        state.set_response_active(True)
        return

    if t == "response.done":
        state.mark_response_done()
        # NOTE: we do NOT clear assistant_speaking here; playback controls that
        return

    # Audio from assistant
    if t in ("response.output_audio.delta", "response.audio.delta"):
        delta_b64 = evt.get("delta")
        if delta_b64:
            state.assistant_speaking.set()
            try:
                play_q.put_nowait(base64.b64decode(delta_b64))
            except Exception:
                pass
        return

    # Errors
    if t == "error":
        err = evt.get("error", {})
        code = err.get("code")
        print("❌ Server error:", json.dumps(evt, indent=2))

        # If server says there's still an active response, retry shortly.
        if code == "conversation_already_has_active_response":
            schedule_retry(state, send_q)
        return


def on_error(ws, error):
    print("❌ WebSocket error:", error)


def on_close(ws, code, msg, state: RuntimeState) -> None:
    print("🔌 Closed:", code, msg)
    state.connected.clear()
    state.session_ready.clear()
    state.set_response_active(False)
    state.assistant_speaking.clear()


def build_app(state: RuntimeState, send_q, play_q) -> websocket.WebSocketApp:
    return websocket.WebSocketApp(
        settings.WS_URL,
        header=settings.build_ws_headers(),
        on_open=lambda ws: on_open(ws, state, send_q),
        on_message=lambda ws, message: on_message(ws, message, state, send_q, play_q),
        on_error=on_error,
        on_close=lambda ws, code, msg: on_close(ws, code, msg, state),
    )

