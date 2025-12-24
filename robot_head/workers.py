import json
import threading
import time

from robot_head.audio.input import mic_stream_worker
from robot_head.audio.output import playback_loop
from robot_head.realtime_client import safe_put_send
from robot_head.state import RuntimeState


def run_ws_forever(ws_app) -> None:
    ws_app.run_forever(ping_interval=20, ping_timeout=10)


def sender_worker(ws_app, send_q, state: RuntimeState) -> None:
    while not state.stop_all.is_set():
        try:
            obj = send_q.get(timeout=0.1)
        except Exception:
            continue

        if obj.get("type") == "response.create":
            print("SENDING response.create:", obj)

        try:
            ws_app.send(json.dumps(obj))
        except Exception as e:
            print("❌ Send failed:", e)


def start_sender(ws_app, send_q, state: RuntimeState) -> threading.Thread:
    t = threading.Thread(target=sender_worker, args=(ws_app, send_q, state), daemon=True)
    t.start()
    return t


def start_playback(play_q, state: RuntimeState) -> threading.Thread:
    t = threading.Thread(target=playback_loop, args=(play_q, state), daemon=True)
    t.start()
    return t


def start_mic(send_q, state: RuntimeState) -> threading.Thread:
    t = threading.Thread(target=mic_stream_worker, args=(send_q, state), daemon=True)
    t.start()
    return t


def wait_forever(state: RuntimeState) -> None:
    try:
        while True:
            time.sleep(0.5)
    except KeyboardInterrupt:
        print("\nStopping...")
    finally:
        state.stop_all.set()

