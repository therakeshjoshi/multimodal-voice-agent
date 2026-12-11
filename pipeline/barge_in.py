"""
Interruption Handling — Barge-In Detection (Phase 4).

When the system is generating/playing audio and the user starts
speaking again, we need to:
  1. Detect the interruption (VAD fires during playback)
  2. Cancel VLM generation
  3. Cancel TTS synthesis
  4. Stop audio playback on the client
  5. All within 150ms

This module coordinates the cancellation across all pipeline
components using asyncio Events.
"""

import asyncio
import time
from profiling.metrics import tracker


class BargeInController:
    """
    Central coordinator for barge-in events.

    Components register themselves and get notified when
    an interruption is detected. The controller measures
    cancellation latency end-to-end.
    """

    def __init__(self):
        self._is_responding = False
        self._vlm = None
        self._tts = None
        self._client_cancel_callback = None
        self._barge_in_count = 0

    def register_components(self, vlm, tts, client_cancel_callback=None):
        self._vlm = vlm
        self._tts = tts
        self._client_cancel_callback = client_cancel_callback

    def set_responding(self, state: bool):
        """Mark whether the system is currently generating a response."""
        self._is_responding = state

    @property
    def is_responding(self) -> bool:
        return self._is_responding

    async def handle_barge_in(self):
        """
        Called by VAD when speech is detected during response playback.
        Propagates cancel signals to all active components.
        """
        if not self._is_responding:
            return

        tracker.start("barge_in_cancel")
        self._barge_in_count += 1
        print(f"[BARGE-IN] interruption #{self._barge_in_count} detected!")

        # fire cancellations concurrently
        cancel_tasks = []

        if self._vlm:
            self._vlm.cancel()

        if self._tts:
            self._tts.cancel()

        # tell the client to stop playback
        if self._client_cancel_callback:
            cancel_tasks.append(
                asyncio.create_task(self._client_cancel_callback())
            )

        if cancel_tasks:
            await asyncio.gather(*cancel_tasks, return_exceptions=True)

        self._is_responding = False
        elapsed = tracker.stop("barge_in_cancel")
        tracker.record("barge_in_latency", elapsed)
        print(f"[BARGE-IN] all components cancelled in {elapsed:.1f}ms")

    @property
    def stats(self) -> dict:
        return {
            "total_barge_ins": self._barge_in_count,
            "latency": tracker.summary("barge_in_latency")
        }
