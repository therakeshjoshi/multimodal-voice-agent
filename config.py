import os
from pathlib import Path

# load .env file so API keys are available via os.getenv
_env_path = Path(__file__).resolve().parent / ".env"
if _env_path.exists():
    with open(_env_path) as fh:
        for line in fh:
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                key, _, val = line.partition("=")
                val = val.strip().strip('"').strip("'")
                os.environ.setdefault(key.strip(), val)

# server
HOST = os.getenv("HOST", "0.0.0.0")
PORT = int(os.getenv("PORT", 8000))

# audio params
SAMPLE_RATE = 16000
CHANNELS = 1
CHUNK_DURATION_MS = 30          # each audio chunk from browser
AUDIO_FORMAT = "pcm_s16le"      # 16-bit signed little-endian PCM

# vad
VAD_THRESHOLD = 0.45            # silero confidence cutoff
SPEECH_PAD_MS = 300             # padding after speech ends before we finalize
MIN_SPEECH_MS = 250             # ignore very short bursts (coughs etc)
MIN_SILENCE_MS = 600            # silence duration to consider speech finished

# visual buffer
MAX_KEYFRAMES = 1               # single frame = fastest VLM response
FRAME_DIFF_THRESHOLD = 0.08    # structural similarity threshold for new keyframe
FRAME_INTERVAL_MS = 500         # minimum gap between captured frames
TARGET_FRAME_SIZE = (256, 256)  # small frames = fewer tokens for Groq
JPEG_QUALITY = 30               # aggressive compression — fewer bytes over wire

# inference — backend selection
# "groq" = Groq LPU (fastest, ~200-400ms first token)
# "gemini" = Google Gemini Flash (fallback)
VLM_BACKEND = os.getenv("VLM_BACKEND", "groq")

# groq (primary — ultra-low latency via custom LPU hardware)
GROQ_API_KEY = os.getenv("GROQ_API_KEY", "")
GROQ_MODEL = "qwen/qwen3.8-27b"

# gemini (fallback)
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "")
GEMINI_MODEL = "gemini-3.5-flash-lite"

MAX_OUTPUT_TOKENS = 40          # ultra-short = fastest first-token + less TTS work
TEMPERATURE = 0.7

# tts — backend selection
# "silero" = local Silero TTS (fast ~80ms, needs torch)
# "edge"   = Microsoft edge-tts (network ~960ms, higher quality)
TTS_BACKEND = os.getenv("TTS_BACKEND", "silero")
TTS_VOICE = "en-US-AriaNeural"  # edge-tts voice (fallback)
TTS_RATE = "+20%"               # edge-tts speech rate
SILERO_SPEAKER = "en_0"         # silero v3 speaker id (en_0..en_117)
SILERO_SAMPLE_RATE = 48000      # silero output sample rate
USE_BROWSER_TTS = False         # server-side TTS (mic stays live for barge-in)

# barge-in
BARGE_IN_CANCEL_TIMEOUT_MS = 150

# profiling
ENABLE_PROFILING = True