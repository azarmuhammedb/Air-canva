"""Hand landmark interpretation and gesture hold timing."""

from dataclasses import dataclass
import math
import time

from config import (
    CLEAR_COOLDOWN_SECONDS,
    CLEAR_HOLD_SECONDS,
    SELECTION_HOLD_SECONDS,
    SELECTION_PINCH_PALM_RATIO,
)
from modules.hand_tracker import Hand


@dataclass(frozen=True)
class Gesture:
    pinching: bool
    selecting: bool
    clear_requested: bool
    drawing: bool
    erasing: bool
    open_palm: bool


class GestureDetector:
    """Recognize drawing, erasing, selection, and clear gestures."""

    def __init__(self) -> None:
        self._pinch_started: float | None = None
        self._palm_started: float | None = None
        self._last_clear = float("-inf")
        self._clear_latched = False

    @staticmethod
    def _distance(a: tuple[int, int], b: tuple[int, int]) -> float:
        return math.hypot(a[0] - b[0], a[1] - b[1])

    def update(self, hand: Hand) -> Gesture:
        """Classify a hand pose and update timed gesture state."""
        points = hand.landmarks
        margin = 8
        index_up = points[8][1] < points[6][1] - margin
        middle_up = points[12][1] < points[10][1] - margin
        ring_up = points[16][1] < points[14][1] - margin
        little_up = points[20][1] < points[18][1] - margin

        palm_width = max(self._distance(points[5], points[17]), 1.0)
        thumb_up = self._distance(points[4], points[5]) > palm_width * 0.45
        pinch_ratio = self._distance(points[4], points[8]) / palm_width
        pinching = pinch_ratio < SELECTION_PINCH_PALM_RATIO
        open_palm = thumb_up and index_up and middle_up and ring_up and little_up
        now = time.monotonic()

        if pinching:
            if self._pinch_started is None:
                self._pinch_started = now
        else:
            self._pinch_started = None
        selecting = (
            pinching
            and self._pinch_started is not None
            and now - self._pinch_started >= SELECTION_HOLD_SECONDS
        )

        clear_requested = False
        if open_palm:
            if self._palm_started is None:
                self._palm_started = now
            if (
                not self._clear_latched
                and now - self._palm_started >= CLEAR_HOLD_SECONDS
                and now - self._last_clear >= CLEAR_COOLDOWN_SECONDS
            ):
                clear_requested = True
                self._last_clear = now
                self._clear_latched = True
        else:
            self._palm_started = None
            self._clear_latched = False

        return Gesture(
            pinching=pinching,
            selecting=selecting,
            clear_requested=clear_requested,
            drawing=index_up and not middle_up and not ring_up and not little_up,
            erasing=index_up and middle_up and not ring_up and not little_up,
            open_palm=open_palm,
        )
