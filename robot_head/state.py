import queue
import threading
import time
from dataclasses import dataclass, field
from typing import Optional, Tuple

from robot_head import settings


def make_queues() -> Tuple["queue.Queue[dict]", "queue.Queue[bytes]"]:
    send_q: "queue.Queue[dict]" = queue.Queue(maxsize=settings.SEND_QUEUE_MAX)
    play_q: "queue.Queue[bytes]" = queue.Queue(maxsize=settings.PLAY_QUEUE_MAX)
    return send_q, play_q


@dataclass
class RuntimeState:
    connected: threading.Event = field(default_factory=threading.Event)
    session_ready: threading.Event = field(default_factory=threading.Event)
    stop_all: threading.Event = field(default_factory=threading.Event)
    assistant_speaking: threading.Event = field(default_factory=threading.Event)

    last_server_event_type: Optional[str] = None

    _response_active: bool = False
    _last_response_done_ts: float = 0.0
    resp_lock: threading.Lock = field(default_factory=threading.Lock)

    _last_commit_ts: float = 0.0
    commit_lock: threading.Lock = field(default_factory=threading.Lock)

    _retry_scheduled: bool = False
    retry_lock: threading.Lock = field(default_factory=threading.Lock)

    def set_response_active(self, val: bool) -> None:
        with self.resp_lock:
            self._response_active = val

    def is_response_active(self) -> bool:
        with self.resp_lock:
            return self._response_active

    def mark_response_done(self) -> None:
        with self.resp_lock:
            self._last_response_done_ts = time.time()
            self._response_active = False

    def post_done_cooldown_ok(self) -> bool:
        with self.resp_lock:
            return (time.time() - self._last_response_done_ts) >= settings.POST_DONE_COOLDOWN_SEC

    def can_fire_commit(self) -> bool:
        now = time.time()
        with self.commit_lock:
            if now - self._last_commit_ts < settings.MIN_SECONDS_BETWEEN_COMMITS:
                return False
            self._last_commit_ts = now
            return True

    def try_schedule_retry(self) -> bool:
        with self.retry_lock:
            if self._retry_scheduled:
                return False
            self._retry_scheduled = True
            return True

    def clear_retry(self) -> None:
        with self.retry_lock:
            self._retry_scheduled = False

    def set_last_server_event_type(self, event_type: Optional[str]) -> None:
        self.last_server_event_type = event_type

