"""
Speech recognition with dual backends.

Primary: Groq Whisper API — sends audio to Groq's LPU hardware
running whisper-large-v3-turbo. Typical latency 100-200ms because
the model runs on dedicated silicon, not shared GPU instances.

Fallback: faster-whisper local — the tiny model on CPU with int8,
around 400-500ms per utterance. Used when Groq key is missing or
the API call fails.
"""

import io
import os
import time
import tempfile
import wave
import numpy as np
from profiling.metrics import tracker
from config import GROQ_API_KEY


def _pcm_to_wav_bytes(pcm_audio: bytes, sample_rate: int = 16000) -> bytes:
    """Wrap raw PCM bytes in a WAV header for the Groq API."""
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)          # 16-bit
        wf.setframerate(sample_rate)
        wf.writeframes(pcm_audio)
    return buf.getvalue()


class ASREngine:

    def __init__(self):
        # always try Groq first — ~150ms vs ~500ms local
        # fall back to local only if Groq key is truly missing
        from config import GROQ_API_KEY as _key
        self._use_groq = bool(_key)

        if self._use_groq:
            self._setup_groq()
        else:
            self._setup_local()

    # -- backend setup -------------------------------------------------

    def _setup_groq(self):
        from openai import OpenAI
        self._client = OpenAI(
            api_key=GROQ_API_KEY,
            base_url="https://api.groq.com/openai/v1"
        )
        print("[ASR] using Groq whisper-large-v3-turbo")

    def _setup_local(self):
        from faster_whisper import WhisperModel
        print("[ASR] loading local whisper-tiny model (int8)...")
        self._model = WhisperModel(
            "tiny", device="cpu", compute_type="int8"
        )
        print("[ASR] local model ready")

    # -- transcription -------------------------------------------------

    @staticmethod
    def _trim_silence(pcm_audio: bytes, sample_rate: int = 16000) -> bytes:
        """
        Trim leading/trailing silence from speech audio.

        The VAD buffers include padding (SPEECH_PAD_MS) and sometimes
        captures long silence tails. Logs showed 4+ seconds of audio
        for single words like "up" — trimming this speeds up Groq
        Whisper significantly since processing time scales with
        audio duration.
        """
        samples = np.frombuffer(pcm_audio, dtype=np.int16).astype(np.float32)
        if len(samples) < 1600:  # less than 100ms, don't trim
            return pcm_audio

        # compute energy in 20ms windows
        window_size = int(0.02 * sample_rate)  # 320 samples at 16kHz
        energies = []
        for i in range(0, len(samples) - window_size, window_size):
            window = samples[i:i + window_size]
            energies.append(np.sqrt(np.mean(window ** 2)))

        if not energies:
            return pcm_audio

        energies = np.array(energies)
        # threshold: 5% of peak energy or absolute minimum of 50
        threshold = max(np.max(energies) * 0.05, 50.0)

        above = np.where(energies > threshold)[0]
        if len(above) == 0:
            return pcm_audio

        # keep 40ms before first speech, 80ms after last speech
        start_win = max(0, above[0] - 2)
        end_win = min(len(energies), above[-1] + 4)

        start_sample = start_win * window_size
        end_sample = min(end_win * window_size, len(samples))

        trimmed = samples[start_sample:end_sample].astype(np.int16)
        saved_ms = (len(samples) - len(trimmed)) / sample_rate * 1000
        if saved_ms > 100:
            print(f"[ASR] trimmed {saved_ms:.0f}ms of silence "
                  f"({len(pcm_audio)} -> {len(trimmed) * 2} bytes)")
        return trimmed.tobytes()

    def transcribe(self, pcm_audio: bytes, sample_rate: int = 16000) -> str:
        tracker.start("asr_transcribe")

        # trim silence before sending to ASR — massive speedup
        # for padded speech buffers (4s -> 1.5s typical)
        pcm_audio = self._trim_silence(pcm_audio, sample_rate)

        if self._use_groq:
            text = self._transcribe_groq(pcm_audio, sample_rate)
        else:
            text = self._transcribe_local(pcm_audio, sample_rate)

        elapsed = tracker.stop("asr_transcribe")
        print(f"[ASR] '{text}' ({elapsed:.0f}ms)")
        return text

    def _transcribe_groq(self, pcm_audio, sample_rate):
        try:
            wav_data = _pcm_to_wav_bytes(pcm_audio, sample_rate)
            wav_file = io.BytesIO(wav_data)
            wav_file.name = "speech.wav"

            result = self._client.audio.transcriptions.create(
                model="whisper-large-v3-turbo",
                file=wav_file,
                language="en",
                response_format="text"
            )
            return result.strip() if isinstance(result, str) else str(result).strip()

        except Exception as exc:
            print(f"[ASR] groq whisper failed ({exc}), trying local fallback")
            if not hasattr(self, "_model"):
                self._setup_local()
            return self._transcribe_local(pcm_audio, sample_rate)

    def _transcribe_local(self, pcm_audio, sample_rate):
        try:
            audio_np = np.frombuffer(pcm_audio, dtype=np.int16)
            audio_float = audio_np.astype(np.float32) / 32768.0

            segments, _ = self._model.transcribe(
                audio_float,
                beam_size=1,
                language="en",
                vad_filter=False,
                without_timestamps=True
            )
            parts = [seg.text for seg in segments]
            return " ".join(parts).strip()

        except Exception as exc:
            print(f"[ASR] local transcription error: {exc}")
            return ""