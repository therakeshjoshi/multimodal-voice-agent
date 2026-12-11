"""
Pipeline Orchestrator.

This is the central coordinator that wires all four phases
together into an event-driven streaming pipeline.

Architecture overview:
  Browser → WebSocket → [audio_queue, video_queue]
                             ↓              ↓
                         VAD Processor  Visual Processor
                             ↓              ↓
                     (speech_end event)  (keyframe buffer)
                             ↓              ↓
                         ASR Engine    →  merge  → VLM (streaming)
                                                     ↓
                                               TTS (streaming)
                                                     ↓
                                              WebSocket → Browser

  Barge-in: VAD detects speech during response → cancel VLM + TTS
"""

import asyncio
import json
import time
from pipeline.vad import VADProcessor
from pipeline.visual_buffer import VisualProcessor
from pipeline.asr import ASREngine
from pipeline.inference import StreamingVLM
from pipeline.tts import StreamingTTS
from pipeline.barge_in import BargeInController
from profiling.metrics import tracker
from config import USE_BROWSER_TTS


class PipelineOrchestrator:
    """
    Manages a single client session.
    Each WebSocket connection gets its own orchestrator instance.
    """

    def __init__(self, websocket):
        self.ws = websocket
        self.audio_queue = asyncio.Queue(maxsize=100)
        self.video_queue = asyncio.Queue(maxsize=30)

        # initialize all components
        self.asr = ASREngine()
        self.vlm = StreamingVLM()
        self.tts = StreamingTTS()
        self.barge_in = BargeInController()

        self.visual_processor = VisualProcessor()
        self.vad_processor = VADProcessor(
            on_speech_start=self._on_speech_start,
            on_speech_end=self._on_speech_end
        )

        # wire up barge-in
        self.barge_in.register_components(
            vlm=self.vlm,
            tts=self.tts,
            client_cancel_callback=self._send_cancel_to_client
        )

        self._tasks = []

    async def start(self):
        """Launch all async processing loops."""
        self._tasks = [
            asyncio.create_task(self.vad_processor.run(self.audio_queue)),
            asyncio.create_task(self.visual_processor.run(self.video_queue)),
        ]
        print("[ORCH] pipeline started")

        # tell browser which audio format TTS will produce
        try:
            await self.ws.send_json({
                "type": "config",
                "audio_format": self.tts.audio_mime
            })
        except Exception:
            pass  # non-critical

    async def stop(self):
        """Clean shutdown."""
        self.vad_processor.stop()
        self.visual_processor.stop()
        for t in self._tasks:
            t.cancel()
        print("[ORCH] pipeline stopped")
        print(tracker.dump_all())
        print(f"[ORCH] visual buffer stats: {self.visual_processor.buffer.stats}")
        print(f"[ORCH] barge-in stats: {self.barge_in.stats}")

    async def feed_audio(self, data: bytes):
        """Called when audio chunk arrives from WebSocket."""
        try:
            self.audio_queue.put_nowait(data)
        except asyncio.QueueFull:
            pass  # drop oldest if backed up

    async def feed_video(self, data: bytes):
        """Called when video frame arrives from WebSocket."""
        try:
            self.video_queue.put_nowait(data)
        except asyncio.QueueFull:
            # drop frame — visual buffer handles this gracefully
            try:
                self.video_queue.get_nowait()
                self.video_queue.put_nowait(data)
            except asyncio.QueueEmpty:
                pass

    async def _on_speech_start(self):
        """VAD detected the user started talking."""
        print("[ORCH] speech started")

        # if system is currently responding, trigger barge-in
        if self.barge_in.is_responding:
            await self.barge_in.handle_barge_in()

        await self._send_json({"type": "speech_start"})

    async def _on_speech_end(self, speech_audio: bytes):
        """VAD detected the user finished an utterance."""
        print(f"[ORCH] speech ended, {len(speech_audio)} bytes of audio")

        # if we were still marked responding from the previous turn
        # (audio was playing), reset it now — a new turn is starting
        if self.barge_in.is_responding:
            self.barge_in.set_responding(False)

        tracker.start("end_to_end_ttfab")

        await self._send_json({"type": "speech_end"})

        # run ASR and grab keyframes in parallel — the frame
        # capture is instant (just reading the buffer) but doing
        # both at once shaves a few ms off the sequential path
        loop = asyncio.get_event_loop()
        asr_future = loop.run_in_executor(
            None, self.asr.transcribe, speech_audio
        )
        keyframes = self.visual_processor.buffer.get_keyframes()

        transcript = await asr_future

        if not transcript or transcript.isspace():
            print("[ORCH] empty transcript, skipping")
            return

        await self._send_json({
            "type": "transcript",
            "text": transcript
        })

        print(f"[ORCH] sending {len(keyframes)} keyframes + transcript to VLM")

        # mark system as responding (enables barge-in detection)
        self.barge_in.set_responding(True)

        # track when the user actually hears the first byte
        first_byte_time = None
        ttfab_start = time.perf_counter()

        if USE_BROWSER_TTS:
            # fast path — send text to browser, let speechSynthesis
            # handle audio locally (saves ~1200ms network round-trip)
            text_buf = ""
            first_text_sent = False

            async def on_vlm_token_browser(text_chunk):
                nonlocal text_buf, first_text_sent, first_byte_time
                text_buf += text_chunk

                # flush on sentence boundary or after 3+ words
                should_flush = False
                for end in [". ", "! ", "? ", ".\n", "!\n", "?\n"]:
                    if end in text_buf:
                        should_flush = True
                        break
                if not should_flush and len(text_buf.split()) >= 3:
                    for sep in [", ", "; "]:
                        if sep in text_buf:
                            should_flush = True
                            break

                if should_flush and text_buf.strip():
                    chunk_to_send = text_buf.strip()
                    text_buf = ""
                    if not first_text_sent:
                        first_text_sent = True
                        first_byte_time = (
                            time.perf_counter() - ttfab_start
                        ) * 1000
                        print(
                            f"[ORCH] real TTFAB (first text "
                            f"to browser): {first_byte_time:.0f}ms"
                        )
                        tracker.record(
                            "real_ttfab", first_byte_time
                        )
                    await self._send_json({
                        "type": "speak_text",
                        "text": chunk_to_send
                    })

            response = await self.vlm.generate_streaming(
                transcript=transcript,
                keyframes_b64=keyframes,
                token_callback=on_vlm_token_browser
            )

            # flush remaining text
            if text_buf.strip():
                if not first_text_sent:
                    first_byte_time = (
                        time.perf_counter() - ttfab_start
                    ) * 1000
                    tracker.record(
                        "real_ttfab", first_byte_time
                    )
                await self._send_json({
                    "type": "speak_text",
                    "text": text_buf.strip()
                })
            await self._send_json({"type": "speak_done"})

        else:
            # server-side TTS path (silero or edge-tts fallback)
            async def send_audio_tracked(audio_bytes):
                nonlocal first_byte_time
                if first_byte_time is None:
                    first_byte_time = (
                        time.perf_counter() - ttfab_start
                    ) * 1000
                    print(
                        f"[ORCH] real TTFAB (first audio "
                        f"byte): {first_byte_time:.0f}ms"
                    )
                    tracker.record(
                        "real_ttfab", first_byte_time
                    )
                await self._send_audio_chunk(audio_bytes)

            tts_task = asyncio.create_task(
                self.tts.synthesize_stream(send_audio_tracked)
            )

            async def on_vlm_token(text_chunk):
                await self.tts.feed_text(text_chunk)

            response = await self.vlm.generate_streaming(
                transcript=transcript,
                keyframes_b64=keyframes,
                token_callback=on_vlm_token
            )

            await self.tts.flush()
            await tts_task

        # don't clear responding here — audio is still playing
        # in the browser. For browser TTS path we clear after
        # speak_done; for server TTS the client sends playback_done.
        # As a safety timeout, clear after 30s regardless.
        if USE_BROWSER_TTS:
            self.barge_in.set_responding(False)
        # else: stays True until client sends playback_done or
        # the next speech_end event resets it

        total_turn = tracker.stop("end_to_end_ttfab")
        tracker.record("total_ttfab", total_turn)

        # clear visual buffer for next turn
        self.visual_processor.buffer.clear()

        real_ttfab = first_byte_time or total_turn
        await self._send_json({
            "type": "response_complete",
            "text": response,
            "ttfab_ms": round(real_ttfab, 1)
        })

        print(
            f"[ORCH] turn done — "
            f"TTFAB: {real_ttfab:.0f}ms, "
            f"total: {total_turn:.0f}ms"
        )

    async def handle_barge_in(self):
        """Called when the client triggers barge-in (voice or button)."""
        if self.barge_in.is_responding:
            print("[ORCH] handling client-initiated barge-in")
            await self.barge_in.handle_barge_in()
        else:
            print("[ORCH] barge-in ignored — not currently responding")

    def handle_playback_done(self):
        """Called when browser finishes playing all audio chunks."""
        if self.barge_in.is_responding:
            self.barge_in.set_responding(False)
            print("[ORCH] playback done — no longer responding")

    async def _send_audio_chunk(self, audio_bytes: bytes):
        """Send synthesized audio back to the browser."""
        try:
            await self.ws.send_bytes(audio_bytes)
        except Exception as e:
            print(f"[ORCH] failed to send audio: {e}")

    async def _send_cancel_to_client(self):
        """Tell the browser to stop audio playback immediately."""
        await self._send_json({"type": "barge_in_cancel"})

    async def _send_json(self, data: dict):
        try:
            await self.ws.send_text(json.dumps(data))
        except Exception:
            pass