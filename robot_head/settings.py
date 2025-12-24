import os

# Model / endpoint
MODEL = os.environ.get("OPENAI_REALTIME_MODEL", "gpt-realtime-mini")
WS_URL = f"wss://api.openai.com/v1/realtime?model={MODEL}"

# Audio configuration
SAMPLE_RATE = 24000
CHANNELS = 1
DTYPE = "int16"
CHUNK_MS = 20
CHUNK_SAMPLES = int(SAMPLE_RATE * CHUNK_MS / 1000)

# Mic gate
MIC_RMS_THRESHOLD = int(os.environ.get("MIC_RMS_THRESHOLD", "200"))

# Timing controls
MIN_SECONDS_BETWEEN_COMMITS = 0.1
POST_DONE_COOLDOWN_SEC = 0.15
RETRY_AFTER_ACTIVE_ERROR_SEC = 0.25

# Queue sizes
SEND_QUEUE_MAX = 5000
PLAY_QUEUE_MAX = 3000

# Behavior
INSTRUCTIONS = (
    "You are a male assistent robot with a low soothing voice. "
    "Your entausiastic and have a bit of a robotic voice"
)

OPENAI_API_KEY = os.environ.get("OPENAI_API_KEY")
if not OPENAI_API_KEY:
    raise RuntimeError("OPENAI_API_KEY missing. Set it in PyCharm Run Config env vars.")


def build_ws_headers() -> list[str]:
    return [
        f"Authorization: Bearer {OPENAI_API_KEY}",
        "OpenAI-Beta: realtime=v1",
    ]

