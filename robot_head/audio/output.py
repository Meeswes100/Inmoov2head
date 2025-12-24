import time

import sounddevice as sd

from robot_head import settings
from robot_head.state import RuntimeState


def playback_loop(play_q, state: RuntimeState) -> None:
    # When queue drains, clear assistant_speaking after a short tail
    tail_silence_sec = 0.25
    last_write = 0.0

    with sd.RawOutputStream(
        samplerate=settings.SAMPLE_RATE,
        channels=settings.CHANNELS,
        dtype=settings.DTYPE,
        blocksize=0,
    ) as out:
        while not state.stop_all.is_set():
            try:
                chunk = play_q.get(timeout=0.1)
            except Exception:
                if state.assistant_speaking.is_set() and (time.time() - last_write) > tail_silence_sec:
                    state.assistant_speaking.clear()
                continue

            out.write(chunk)
            last_write = time.time()
            state.assistant_speaking.set()

