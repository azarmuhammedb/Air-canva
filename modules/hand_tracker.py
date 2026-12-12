"""MediaPipe hand detection and adaptive landmark smoothing."""

from dataclasses import dataclass
import time

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks.python import vision
from mediapipe.tasks.python.core.base_options import BaseOptions

from config import (
    DETECTION_CONFIDENCE,
    MAX_HANDS,
    MODEL_PATH,
    PRESENCE_CONFIDENCE,
    TRACKING_CONFIDENCE,
)


@dataclass(frozen=True)
class Hand:
    """Pixel coordinates for the 21 hand landmarks."""

    landmarks: tuple[tuple[int, int], ...]

    @property
    def index_tip(self) -> tuple[int, int]:
        return self.landmarks[8]


class HandTracker:
    """Detect one hand and smooth its landmark positions."""

    def __init__(self) -> None:
        if not MODEL_PATH.is_file():
            raise FileNotFoundError(f"Hand landmark model not found: {MODEL_PATH}")

        options = vision.HandLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=str(MODEL_PATH)),
            running_mode=vision.RunningMode.VIDEO,
            num_hands=MAX_HANDS,
            min_hand_detection_confidence=DETECTION_CONFIDENCE,
            min_hand_presence_confidence=PRESENCE_CONFIDENCE,
            min_tracking_confidence=TRACKING_CONFIDENCE,
        )
        self._landmarker = vision.HandLandmarker.create_from_options(options)
        self._previous: np.ndarray | None = None
        self._previous_time: float | None = None
        self._last_timestamp_ms = -1

    def detect(self, frame: np.ndarray) -> Hand | None:
        """Return smoothed pixel coordinates for the first detected hand."""
        height, width = frame.shape[:2]
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
        timestamp_ms = time.monotonic_ns() // 1_000_000
        timestamp_ms = max(timestamp_ms, self._last_timestamp_ms + 1)
        self._last_timestamp_ms = timestamp_ms

        result = self._landmarker.detect_for_video(image, timestamp_ms)
        if not result.hand_landmarks:
            self._previous = None
            self._previous_time = None
            return None

        points = np.array(
            [(landmark.x * width, landmark.y * height) for landmark in result.hand_landmarks[0]],
            dtype=np.float32,
        )
        now = time.monotonic()
        if self._previous is not None and self._previous_time is not None:
            elapsed = max(now - self._previous_time, 1 / 120)
            speed = float(np.linalg.norm(points - self._previous, axis=1).mean() / elapsed)
            alpha = min(0.9, max(0.35, 0.35 + speed / 3000))
            points = alpha * points + (1 - alpha) * self._previous

        self._previous = points
        self._previous_time = now
        pixels = tuple((int(round(x)), int(round(y))) for x, y in points)
        return Hand(pixels)

    def close(self) -> None:
        """Release the MediaPipe task."""
        self._landmarker.close()
