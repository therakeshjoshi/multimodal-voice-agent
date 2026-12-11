"""
Dynamic Visual Buffering & Token Optimization (Phase 2).

The webcam sends 30fps but we can't feed all of that to the VLM.
This module picks the frames that actually matter:
  - Skips frames that look almost identical to the last keyframe
  - Uses structural similarity (SSIM) to measure visual change
  - Maintains a rolling buffer of the N most informative frames
  - Resizes frames before they go to the model

The goal: give the VLM enough visual context to understand
what's happening, without blowing up latency or token count.
"""

import cv2
import numpy as np
import time
import asyncio
import base64
from io import BytesIO
from PIL import Image
from collections import deque

from config import (
    MAX_KEYFRAMES, FRAME_DIFF_THRESHOLD,
    FRAME_INTERVAL_MS, TARGET_FRAME_SIZE,
    JPEG_QUALITY
)
from profiling.metrics import tracker


def compute_frame_difference(frame_a: np.ndarray, frame_b: np.ndarray) -> float:
    """
    Compute normalized pixel difference between two frames.
    Returns value between 0 (identical) and 1 (completely different).

    Using mean absolute difference on grayscale — faster than SSIM
    and good enough for detecting scene changes.
    """
    gray_a = cv2.cvtColor(frame_a, cv2.COLOR_BGR2GRAY)
    gray_b = cv2.cvtColor(frame_b, cv2.COLOR_BGR2GRAY)

    # resize to same dimensions for comparison
    h, w = 160, 160
    gray_a = cv2.resize(gray_a, (w, h))
    gray_b = cv2.resize(gray_b, (w, h))

    diff = np.mean(np.abs(gray_a.astype(float) - gray_b.astype(float))) / 255.0
    return diff


def frame_to_base64(frame: np.ndarray, size: tuple = TARGET_FRAME_SIZE) -> str:
    """Resize and encode a frame as base64 JPEG for sending to VLM."""
    resized = cv2.resize(frame, size)
    img = Image.fromarray(cv2.cvtColor(resized, cv2.COLOR_BGR2RGB))
    buf = BytesIO()
    img.save(buf, format="JPEG", quality=JPEG_QUALITY)
    return base64.b64encode(buf.getvalue()).decode("utf-8")


class VisualFrameBuffer:
    """
    Maintains a rolling buffer of visually distinct keyframes.

    Incoming frames are compared against the most recent keyframe.
    If the difference exceeds the threshold AND enough time has passed,
    the new frame gets added to the buffer (oldest dropped if full).
    """

    def __init__(self):
        self._keyframes = deque(maxlen=MAX_KEYFRAMES)
        self._last_capture_time = 0.0
        self._last_raw_frame = None      # most recent frame for comparison
        self._frame_count = 0
        self._accepted_count = 0

    def process_frame(self, frame: np.ndarray) -> bool:
        """
        Evaluate an incoming frame. Returns True if it was accepted
        as a keyframe, False if skipped.
        """
        self._frame_count += 1
        now = time.perf_counter()
        elapsed_ms = (now - self._last_capture_time) * 1000

        # enforce minimum interval between captures
        if elapsed_ms < FRAME_INTERVAL_MS and self._last_raw_frame is not None:
            return False

        if self._last_raw_frame is None:
            # first frame always gets captured
            self._accept_frame(frame, now)
            return True

        tracker.start("frame_diff")
        diff = compute_frame_difference(self._last_raw_frame, frame)
        tracker.stop("frame_diff")

        if diff >= FRAME_DIFF_THRESHOLD:
            self._accept_frame(frame, now)
            return True

        return False

    def _accept_frame(self, frame: np.ndarray, timestamp: float):
        encoded = frame_to_base64(frame)
        self._keyframes.append({
            "image_b64": encoded,
            "timestamp": timestamp,
            "index": self._frame_count
        })
        self._last_raw_frame = frame.copy()
        self._last_capture_time = timestamp
        self._accepted_count += 1

    def get_keyframes(self) -> list:
        """Return current keyframes as list of base64 encoded images."""
        return [kf["image_b64"] for kf in self._keyframes]

    def clear(self):
        """Flush buffer after a turn is processed."""
        self._keyframes.clear()
        # keep last_raw_frame for continuity across turns

    @property
    def stats(self) -> dict:
        return {
            "total_frames": self._frame_count,
            "accepted_frames": self._accepted_count,
            "acceptance_rate": (
                f"{self._accepted_count / max(self._frame_count, 1) * 100:.1f}%"
            ),
            "current_buffer_size": len(self._keyframes)
        }


class VisualProcessor:
    """
    Async wrapper that reads from a frame queue and feeds
    the visual buffer.
    """

    def __init__(self):
        self.buffer = VisualFrameBuffer()
        self._running = False

    async def run(self, frame_queue: asyncio.Queue):
        self._running = True
        while self._running:
            try:
                frame_bytes = await asyncio.wait_for(frame_queue.get(), timeout=0.1)
            except asyncio.TimeoutError:
                continue

            # decode JPEG bytes from browser into opencv frame
            np_arr = np.frombuffer(frame_bytes, dtype=np.uint8)
            frame = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)
            if frame is None:
                continue

            self.buffer.process_frame(frame)

    def stop(self):
        self._running = False