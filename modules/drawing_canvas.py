"""Persistent transparent drawing layer and stroke operations."""

import cv2
import numpy as np

from config import BRUSH_SIZES, COLORS, DEFAULT_BRUSH_SIZE, DEFAULT_COLOR, ERASER_SIZE


class DrawingCanvas:
    """Store colored strokes separately from the live camera frame."""

    def __init__(self, width: int, height: int) -> None:
        self.width = width
        self.height = height
        self._layer = np.zeros((height, width, 3), dtype=np.uint8)
        self._mask = np.zeros((height, width), dtype=np.uint8)
        self._last_point: tuple[int, int] | None = None
        self.color_name = DEFAULT_COLOR
        self.brush_size = DEFAULT_BRUSH_SIZE
        self.eraser_enabled = False

    @property
    def image(self) -> np.ndarray:
        """Return the drawing on a white background for recognition."""
        alpha = self._mask[:, :, None].astype(np.float32) / 255
        white = np.full_like(self._layer, 255)
        return (self._layer * alpha + white * (1 - alpha)).astype(np.uint8)

    def set_color(self, name: str) -> None:
        if name not in COLORS:
            raise ValueError(f"Unknown drawing color: {name}")
        self.color_name = name
        self.eraser_enabled = False

    def set_brush_size(self, name: str) -> None:
        if name not in BRUSH_SIZES:
            raise ValueError(f"Unknown brush size: {name}")
        self.brush_size = name
        self.eraser_enabled = False

    def set_eraser(self, enabled: bool = True) -> None:
        self.eraser_enabled = enabled
        self.stop_stroke()

    def stop_stroke(self) -> None:
        self._last_point = None

    def clear(self) -> None:
        self._layer.fill(0)
        self._mask.fill(0)
        self.stop_stroke()

    def draw(self, point: tuple[int, int], erasing: bool = False) -> None:
        erasing = erasing or self.eraser_enabled
        x = min(max(int(point[0]), 0), self.width - 1)
        y = min(max(int(point[1]), 0), self.height - 1)
        current = (x, y)

        if erasing:
            thickness = ERASER_SIZE
            color = 0
        else:
            thickness = BRUSH_SIZES[self.brush_size]
            color = COLORS[self.color_name]

        if erasing:
            if self._last_point is None:
                cv2.circle(self._mask, current, thickness // 2, 0, -1)
            else:
                cv2.line(self._mask, self._last_point, current, 0, thickness, cv2.LINE_8)
        else:
            if self._last_point is None:
                cv2.circle(self._layer, current, max(1, thickness // 2), color, -1, cv2.LINE_AA)
                cv2.circle(self._mask, current, max(1, thickness // 2), 255, -1, cv2.LINE_AA)
            else:
                cv2.line(self._layer, self._last_point, current, color, thickness, cv2.LINE_AA)
                cv2.line(self._mask, self._last_point, current, 255, thickness, cv2.LINE_AA)
        self._last_point = current

    def overlay(self, frame: np.ndarray) -> np.ndarray:
        """Composite the drawing over a camera frame."""
        alpha = self._mask[:, :, None].astype(np.float32) / 255
        return (self._layer * alpha + frame * (1 - alpha)).astype(np.uint8)
