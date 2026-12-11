"""
Voice Activity Detection using Silero VAD.

Wraps the silero model in an async-friendly interface that processes
raw PCM audio chunks and emits speech start/end events.
"""

import torch
import numpy as np
import time
import asyncio
import os
import urllib.request
from config import (
    SAMPLE_RATE, VAD_THRESHOLD, SPEECH_PAD_MS,
    MIN_SPEECH_MS, MIN_SILENCE_MS
)

# direct download URL for the silero JIT model — avoids reliance
# on torch.hub which can fail behind proxies or firewalls
_SILERO_MODEL_URL = (
    "https://models.silero.ai/models/en/en_v5.jit"
)


def _load_silero_model():
    """
    Try torch.hub first (caches properly), fall back to a direct
    download of the JIT model so we never block on GitHub access.
    """
    # attempt 1 — torch.hub (works when GitHub is reachable)
    try:
        model, _utils = torch.hub.load(
            repo_or_dir="snakers4/silero-vad",
            model="silero_vad",
            trust_repo=True,
        )
        model.eval()
        print("[VAD] loaded via torch.hub")
        return model
    except Exception as hub_err:
        print(f"[VAD] torch.hub unavailable ({hub_err}), "
              "falling back to direct download")

    # attempt 2 — direct JIT download
    cache_dir = os.path.join(
        os.path.expanduser("~"), ".cache", "silero_vad"
    )
    os.makedirs(cache_dir, exist_ok=True)
    model_path = os.path.join(cache_dir, "silero_vad_v5.jit")

    if not os.path.exists(model_path):
        print(f"[VAD] downloading model from {_SILERO_MODEL_URL}")
        urllib.request.urlretrieve(_SILERO_MODEL_URL, model_path)
        print("[VAD] download complete")

    model = torch.jit.load(model_path, map_location="cpu")
    model.eval()
    print("[VAD] loaded from local JIT file")
    return model


class SileroVAD:

    def __init__(self):
        self.model = _load_silero_model()

        self._is_speaking = False
        self._speech_start_t = 0.0
        self._last_voice_t = 0.0
        self._audio_buffer = bytearray()

        # accumulated speech audio for ASR
        self._speech_audio = bytearray()

    def reset_state(self):
        """Reset model hidden state between utterances."""
        self.model.reset_states()
        self._audio_buffer.clear()

    @property
    def is_speaking(self) -> bool:
        return self._is_speaking

    def process_chunk(self, pcm_bytes: bytes) -> dict:
        """
        Feed a chunk of 16-bit PCM audio.
        Returns dict with:
            event: 'speech_start' | 'speech_end' | 'ongoing' | 'silence'
            confidence: float
            speech_audio: bytes (only on speech_end — the full utterance)
        """
        self._audio_buffer.extend(pcm_bytes)

        # silero wants 512-sample windows at 16kHz (32ms)
        window_bytes = 512 * 2  # 16-bit = 2 bytes per sample
        result = {"event": "silence", "confidence": 0.0, "speech_audio": None}

        while len(self._audio_buffer) >= window_bytes:
            window = bytes(self._audio_buffer[:window_bytes])
            self._audio_buffer = self._audio_buffer[window_bytes:]

            audio_tensor = torch.frombuffer(window, dtype=torch.int16).float() / 32768.0
            confidence = self.model(audio_tensor, SAMPLE_RATE).item()
            result["confidence"] = confidence
            now = time.perf_counter()

            if confidence >= VAD_THRESHOLD:
                self._last_voice_t = now

                if not self._is_speaking:
                    self._is_speaking = True
                    self._speech_start_t = now
                    self._speech_audio.clear()
                    result["event"] = "speech_start"

                self._speech_audio.extend(window)
                if result["event"] != "speech_start":
                    result["event"] = "ongoing"

            else:
                if self._is_speaking:
                    # still accumulate during padding
                    self._speech_audio.extend(window)
                    silence_duration = (now - self._last_voice_t) * 1000

                    if silence_duration >= MIN_SILENCE_MS:
                        speech_duration = (now - self._speech_start_t) * 1000

                        if speech_duration >= MIN_SPEECH_MS:
                            result["event"] = "speech_end"
                            result["speech_audio"] = bytes(self._speech_audio)
                        else:
                            # too short, probably a cough or click
                            result["event"] = "silence"

                        self._is_speaking = False
                        self._speech_audio.clear()
                        self.reset_state()

        return result


class VADProcessor:
    """
    Async wrapper around SileroVAD.
    Reads from an audio queue and pushes events to a callback.
    """

    def __init__(self, on_speech_start=None, on_speech_end=None):
        self.vad = SileroVAD()
        self._on_speech_start = on_speech_start
        self._on_speech_end = on_speech_end
        self._running = False

    async def run(self, audio_queue: asyncio.Queue):
        self._running = True
        while self._running:
            try:
                chunk = await asyncio.wait_for(audio_queue.get(), timeout=0.1)
            except asyncio.TimeoutError:
                continue

            result = self.vad.process_chunk(chunk)

            if result["event"] == "speech_start":
                if self._on_speech_start:
                    await self._on_speech_start()

            elif result["event"] == "speech_end":
                if self._on_speech_end:
                    await self._on_speech_end(result["speech_audio"])

    def stop(self):
        self._running = False

    @property
    def is_speaking(self):
        return self.vad.is_speaking