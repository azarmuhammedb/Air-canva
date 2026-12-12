"""OpenCV toolbar and status presentation."""

import time

import cv2
import numpy as np

from config import (
    BRUSH_SIZES,
    COLORS,
    COLOR_SWATCH_SIZE,
    STATUS_HEIGHT,
    TOOLBAR_HEIGHT,
)
from modules.color_selector import ColorSelector
from modules.drawing_canvas import DrawingCanvas
from modules.gesture_detector import Gesture
from modules.hand_tracker import Hand


class UIManager:
    """Draw toolbar controls, notifications, and status text."""

    def __init__(self, selector: ColorSelector) -> None:
        self.selector = selector
        self._notification = ""
        self._notification_until = 0.0

    def notify(self, message: str, duration: float = 1.2) -> None:
        self._notification = message
        self._notification_until = time.monotonic() + duration

    def draw(
        self,
        frame: np.ndarray,
        canvas: DrawingCanvas,
        hand: Hand | None,
        gesture: Gesture | None,
        fps: float,
        status: str,
        recognized_text: str,
    ) -> np.ndarray:
        height, width = frame.shape[:2]
        output = cv2.copyMakeBorder(
            frame, TOOLBAR_HEIGHT, STATUS_HEIGHT, 0, 0, cv2.BORDER_CONSTANT, value=(32, 32, 32)
        )
        cv2.rectangle(output, (0, 0), (width, TOOLBAR_HEIGHT - 1), (35, 35, 35), -1)
        cv2.rectangle(
            output,
            (0, TOOLBAR_HEIGHT + height - 1),
            (width, TOOLBAR_HEIGHT + height + STATUS_HEIGHT),
            (28, 28, 28),
            -1,
        )

        swatch_width, swatch_height = COLOR_SWATCH_SIZE
        for name, (x1, y1, x2, y2) in self.selector.color_items:
            cv2.rectangle(output, (x1, y1), (x2, y2), COLORS[name], -1)
            border = (255, 255, 255) if canvas.color_name == name else (115, 115, 115)
            cv2.rectangle(output, (x1, y1), (x2, y2), border, 3 if canvas.color_name == name else 1)
            cv2.putText(output, name[:1], (x1 + swatch_width // 2 - 5, y1 + swatch_height // 2 + 7),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (20, 20, 20), 2, cv2.LINE_AA)

        for name, (x1, y1, x2, y2) in self.selector.brush_items:
            selected = canvas.brush_size == name
            cv2.rectangle(output, (x1, y1), (x2, y2), (70, 70, 70), -1)
            cv2.rectangle(output, (x1, y1), (x2, y2), (245, 245, 245) if selected else (120, 120, 120),
                          2 if selected else 1)
            center = ((x1 + x2) // 2, y1 + 16)
            cv2.circle(output, center, max(2, BRUSH_SIZES[name] // 2), (240, 240, 240), -1, cv2.LINE_AA)
            cv2.putText(output, name, (x1 + 15, y1 + 40), cv2.FONT_HERSHEY_SIMPLEX, 0.42,
                        (240, 240, 240), 1, cv2.LINE_AA)

        eraser_name, (x1, y1, x2, y2) = self.selector.eraser_item
        cv2.rectangle(output, (x1, y1), (x2, y2), (70, 70, 70), -1)
        cv2.rectangle(
            output,
            (x1, y1),
            (x2, y2),
            (245, 245, 245) if canvas.eraser_enabled else (120, 120, 120),
            2 if canvas.eraser_enabled else 1,
        )
        cv2.putText(
            output,
            eraser_name,
            (x1 + 12, y1 + 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.48,
            (240, 240, 240),
            1,
            cv2.LINE_AA,
        )

        if hand is not None:
            point = hand.index_tip
            cv2.circle(output, (point[0], point[1] + TOOLBAR_HEIGHT), 7, (0, 230, 255), 2)

        bottom_y = TOOLBAR_HEIGHT + height
        cv2.putText(output, f"{status} | {fps:.0f} FPS", (18, bottom_y + 25),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (235, 235, 235), 1, cv2.LINE_AA)
        message = recognized_text or (
            self._notification if time.monotonic() < self._notification_until else ""
        )
        if message:
            cv2.putText(output, message[:120], (18, bottom_y + 54), cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                        (100, 235, 130), 1, cv2.LINE_AA)
        return output
