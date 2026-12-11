"""
Streaming Text-to-Speech with dual backends.

Primary: Silero TTS v3 — local PyTorch model, ~80ms first audio.
Runs on CPU using the same torch install as Silero VAD.
No API key, no network round-trip. This is what makes
sub-500ms TTFAB possible.

Fallback: edge-tts — Microsoft's free TTS API over WebSocket.
Higher voice quality but ~960ms network latency kills TTFAB.
Used when Silero fails to load or TTS_BACKEND="edge".
"""

import asyncio
import io
import re
import struct
import time
import numpy as np
from config import (
    TTS_BACKEND, TTS_VOICE, TTS_RATE,
    SILERO_SPEAKER, SILERO_SAMPLE_RATE
)
from profiling.metrics import tracker


_FALLBACK_VOICES = [
    "en-US-AriaNeural",
    "en-US-JennyNeural",
    "en-US-GuyNeural",
    "en-GB-SoniaNeural",
]


class StreamingTTS:

    def __init__(self):
        self.voice = TTS_VOICE
        self.rate = TTS_RATE
        self._cancel_flag = asyncio.Event()
        self._text_buffer = ""
        self._sentence_queue = asyncio.Queue()
        self._retry_count = 0
        self._backend = TTS_BACKEND
        self._silero_model = None
        self._silero_speaker = SILERO_SPEAKER
        self._silero_sr = SILERO_SAMPLE_RATE
        self.audio_mime = "audio/mpeg"  # default for edge-tts

        if self._backend == "silero":
            try:
                self._load_silero()
                self.audio_mime = "audio/wav"
            except Exception as exc:
                print(f"[TTS] silero load failed: {exc}")
                print("[TTS] falling back to edge-tts")
                self._backend = "edge"

        print(f"[TTS] backend: {self._backend} (mime: {self.audio_mime})")

    def _load_silero(self):
        """Load Silero TTS v3 via torch.hub (same pattern as VAD)."""
        import torch

        # silero-models needs omegaconf at load time
        try:
            import omegaconf  # noqa: F401
        except ImportError:
            raise ImportError(
                "omegaconf is required for Silero TTS — "
                "run: pip install omegaconf"
            )

        print("[TTS] loading Silero TTS v3 model...")
        result = torch.hub.load(
            repo_or_dir='snakers4/silero-models',
            model='silero_tts',
            language='en',
            speaker='v3_en'
        )
        # torch.hub returns (model, ...) tuple — grab the model
        model = result[0] if isinstance(result, (list, tuple)) else result

        # Silero TTS wraps inference internally — not a vanilla
        # nn.Module, so skip .eval() if it's missing
        if hasattr(model, 'eval'):
            model.eval()
        self._silero_model = model

        # warmup — JIT compiles different code paths based on
        # input length, so we run several passes with varying
        # text to fully warm the compiled cache. Without this
        # the first real call takes ~2200ms instead of ~200ms.
        warmup_texts = [
            "Hello, how are you today?",
            "I can see you clearly.",
            "That is a great question, let me think about it for a moment.",
        ]
        for wt in warmup_texts:
            _ = self._silero_model.apply_tts(
                text=wt,
                speaker=self._silero_speaker,
                sample_rate=self._silero_sr
            )

        # also warm the full WAV conversion path
        _ = self._synth_silero("Warmup complete.")

        print(f"[TTS] Silero TTS loaded (speaker={self._silero_speaker}, sr={self._silero_sr})")

    def _synth_silero(self, text: str) -> bytes:
        """
        Synthesize text to WAV bytes using Silero TTS.
        Runs on CPU, typically 50-150ms for a short sentence.
        Returns complete WAV file bytes.
        """
        audio_tensor = self._silero_model.apply_tts(
            text=text,
            speaker=self._silero_speaker,
            sample_rate=self._silero_sr
        )

        # tensor -> 16-bit PCM
        pcm = (audio_tensor.numpy() * 32767).astype(np.int16)

        # build WAV file in memory
        num_samples = len(pcm)
        data_size = num_samples * 2  # 16-bit = 2 bytes per sample

        wav = io.BytesIO()
        wav.write(b'RIFF')
        wav.write(struct.pack('<I', 36 + data_size))
        wav.write(b'WAVE')
        # fmt chunk
        wav.write(b'fmt ')
        wav.write(struct.pack('<I', 16))           # chunk size
        wav.write(struct.pack('<H', 1))            # PCM format
        wav.write(struct.pack('<H', 1))            # mono
        wav.write(struct.pack('<I', self._silero_sr))
        wav.write(struct.pack('<I', self._silero_sr * 2))  # byte rate
        wav.write(struct.pack('<H', 2))            # block align
        wav.write(struct.pack('<H', 16))           # bits per sample
        # data chunk
        wav.write(b'data')
        wav.write(struct.pack('<I', data_size))
        wav.write(pcm.tobytes())

        return wav.getvalue()

    def cancel(self):
        self._cancel_flag.set()
        while not self._sentence_queue.empty():
            try:
                self._sentence_queue.get_nowait()
            except asyncio.QueueEmpty:
                break

    def reset_cancel(self):
        self._cancel_flag.clear()
        self._text_buffer = ""

    @staticmethod
    def _clean_for_speech(text: str) -> str:
        """Strip artifacts that make TTS choke or sound odd."""
        text = re.sub(r'\.{2,}', '.', text)
        text = re.sub(r'!{2,}', '!', text)
        text = re.sub(r'\?{2,}', '?', text)
        text = re.sub(r'[*_`#]', '', text)
        text = re.sub(r'\s+', ' ', text).strip()
        return text

    async def feed_text(self, text_chunk: str):
        """
        Called by VLM as tokens stream in.
        Accumulates text and pushes complete fragments to
        the synthesis queue on sentence boundaries or after
        enough words pile up.
        """
        self._text_buffer += text_chunk

        # check for sentence boundaries
        sentence_enders = [". ", "! ", "? ", ".\n", "!\n", "?\n"]
        for ender in sentence_enders:
            while ender in self._text_buffer:
                idx = self._text_buffer.index(ender) + len(ender)
                sentence = self._text_buffer[:idx].strip()
                self._text_buffer = self._text_buffer[idx:]
                sentence = self._clean_for_speech(sentence)
                if sentence and any(c.isalnum() for c in sentence):
                    await self._sentence_queue.put(sentence)
                return

        # flush early for lower latency
        word_count = len(self._text_buffer.split())
        if word_count >= 2:
            for sep in [", ", "; ", "— ", " - "]:
                pos = self._text_buffer.rfind(sep)
                if pos > 5:
                    cut = pos + len(sep)
                    fragment = self._text_buffer[:cut].strip()
                    self._text_buffer = self._text_buffer[cut:]
                    fragment = self._clean_for_speech(fragment)
                    if fragment and any(c.isalnum() for c in fragment):
                        await self._sentence_queue.put(fragment)
                    return

            # flush after 3+ words unconditionally (was 4)
            if word_count >= 3:
                fragment = self._clean_for_speech(
                    self._text_buffer.strip()
                )
                self._text_buffer = ""
                if fragment and any(c.isalnum() for c in fragment):
                    await self._sentence_queue.put(fragment)

    async def flush(self):
        """Push any remaining text in the buffer."""
        remaining = self._clean_for_speech(self._text_buffer.strip())
        if remaining and any(c.isalnum() for c in remaining):
            await self._sentence_queue.put(remaining)
        self._text_buffer = ""
        await self._sentence_queue.put(None)  # sentinel

    async def synthesize_stream(self, audio_callback):
        """
        Main synthesis loop — pulls sentences from the queue
        and synthesizes audio. Routes to Silero (local) or
        edge-tts (network) based on configured backend.
        """
        self.reset_cancel()

        if self._backend == "silero":
            await self._synth_loop_silero(audio_callback)
        else:
            await self._synth_loop_edge(audio_callback)

    async def _synth_loop_silero(self, audio_callback):
        """Local synthesis — fast path (~80ms per sentence)."""
        loop = asyncio.get_event_loop()
        first_audio = True

        while True:
            if self._cancel_flag.is_set():
                print("[TTS] synthesis cancelled")
                break

            try:
                sentence = await asyncio.wait_for(
                    self._sentence_queue.get(), timeout=0.05
                )
            except asyncio.TimeoutError:
                continue

            if sentence is None:
                break

            if self._cancel_flag.is_set():
                break

            if first_audio:
                tracker.start("tts_first_sentence")

            try:
                # run synthesis in thread pool (CPU-bound)
                wav_bytes = await loop.run_in_executor(
                    None, self._synth_silero, sentence
                )

                if first_audio:
                    elapsed = tracker.stop("tts_first_sentence")
                    print(f"[TTS] first audio in {elapsed:.0f}ms (silero)")
                    first_audio = False

                if not self._cancel_flag.is_set():
                    await audio_callback(wav_bytes)

            except Exception as exc:
                print(f"[TTS] silero synthesis failed: {exc}")
                if first_audio:
                    tracker.stop("tts_first_sentence")
                    first_audio = False

    async def _synth_loop_edge(self, audio_callback):
        """Network synthesis — edge-tts fallback path."""
        import edge_tts

        first_audio = True

        while True:
            if self._cancel_flag.is_set():
                print("[TTS] synthesis cancelled")
                break

            try:
                sentence = await asyncio.wait_for(
                    self._sentence_queue.get(), timeout=0.05
                )
            except asyncio.TimeoutError:
                continue

            if sentence is None:
                break

            if self._cancel_flag.is_set():
                break

            if first_audio:
                tracker.start("tts_first_sentence")

            voices_to_try = [self.voice] + [
                v for v in _FALLBACK_VOICES if v != self.voice
            ]
            synthesized = False

            for voice in voices_to_try:
                if self._cancel_flag.is_set():
                    break
                try:
                    communicate = edge_tts.Communicate(
                        sentence, voice, rate=self.rate
                    )

                    pending = bytearray()
                    min_chunk = 2048

                    async for chunk in communicate.stream():
                        if self._cancel_flag.is_set():
                            break

                        if chunk["type"] == "audio":
                            if first_audio:
                                elapsed = tracker.stop("tts_first_sentence")
                                print(f"[TTS] first audio in {elapsed:.0f}ms (edge)")
                                first_audio = False
                                await audio_callback(chunk["data"])
                                continue

                            pending.extend(chunk["data"])
                            if len(pending) >= min_chunk:
                                await audio_callback(bytes(pending))
                                pending.clear()

                    if pending and not self._cancel_flag.is_set():
                        await audio_callback(bytes(pending))

                    synthesized = True
                    if voice != self.voice:
                        print(f"[TTS] switched to fallback voice: {voice}")
                        self.voice = voice
                    break

                except Exception as e:
                    print(f"[TTS] voice {voice} failed: {e}")
                    await asyncio.sleep(0.3)
                    continue

            if not synthesized:
                print(f"[TTS] all voices failed for: {sentence[:40]}...")