import threading
import time

from robot_head import settings
from robot_head import workers
from robot_head.realtime_client import build_app
from robot_head.state import RuntimeState, make_queues


def main():
    state = RuntimeState()
    send_q, play_q = make_queues()

    ws_app = build_app(state, send_q, play_q)

    # WebSocket thread
    t_ws = threading.Thread(target=workers.run_ws_forever, args=(ws_app,), daemon=True)
    t_ws.start()

    print("Waiting for connection...")
    if not state.connected.wait(timeout=15):
        raise RuntimeError("No connection.")

    # Workers
    sender_t = workers.start_sender(ws_app, send_q, state)
    playback_t = workers.start_playback(play_q, state)

    print("Waiting for session.updated...")
    if not state.session_ready.wait(timeout=15):
        raise RuntimeError("No session.updated received. Check errors above.")

    mic_t = workers.start_mic(send_q, state)

    print("\n🎙️ Started (server VAD).")
    print(f"MIC_RMS_THRESHOLD={settings.MIC_RMS_THRESHOLD} (raise if commits happen while silent)")
    print("While AI speaks, we stream digital silence to prevent feedback.")
    print("Ctrl+C to stop.\n")

    try:
        workers.wait_forever(state)
    finally:
        try:
            ws_app.close()
        except Exception:
            pass
        for t in (sender_t, playback_t, mic_t):
            t.join(timeout=1.0)
        t_ws.join(timeout=1.0)


if __name__ == "__main__":
    main()

