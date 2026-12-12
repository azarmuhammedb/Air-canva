"""Local line-by-line handwriting recognition with TrOCR."""

import cv2
import numpy as np
from PIL import Image

from config import OCR_MODEL_ID


class HandwritingRecognizer:
    """Load TrOCR on demand and recognize lines from a canvas image."""

    def __init__(self) -> None:
        from transformers import pipeline

        self._recognizer = pipeline("image-to-text", model=OCR_MODEL_ID)

    @staticmethod
    def _line_regions(binary: np.ndarray) -> list[tuple[int, int]]:
        occupied = np.flatnonzero(np.any(binary > 0, axis=1))
        if occupied.size == 0:
            return []

        gap_limit = max(8, binary.shape[0] // 100)
        regions: list[tuple[int, int]] = []
        start = previous = int(occupied[0])
        for row in occupied[1:]:
            row = int(row)
            if row - previous > gap_limit:
                regions.append((start, previous + 1))
                start = row
            previous = row
        regions.append((start, previous + 1))
        return regions

    def recognize(self, canvas_image: np.ndarray) -> str:
        """Recognize non-empty handwritten lines from a BGR or grayscale image."""
        if canvas_image.size == 0:
            return ""
        gray = (
            cv2.cvtColor(canvas_image, cv2.COLOR_BGR2GRAY)
            if canvas_image.ndim == 3
            else canvas_image
        )
        _, ink = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)
        regions = self._line_regions(ink)
        if not regions:
            return ""

        pad = max(8, gray.shape[0] // 100)
        results: list[str] = []
        for top, bottom in regions:
            top = max(0, top - pad)
            bottom = min(gray.shape[0], bottom + pad)
            line_ink = ink[top:bottom]
            columns = np.flatnonzero(np.any(line_ink > 0, axis=0))
            if columns.size == 0:
                continue
            left = max(0, int(columns[0]) - pad)
            right = min(gray.shape[1], int(columns[-1]) + 1 + pad)
            line = (255 - ink[top:bottom, left:right]).astype(np.uint8)
            image = Image.fromarray(line).convert("RGB")
            prediction = self._recognizer(image, max_new_tokens=128)
            if prediction and prediction[0].get("generated_text", "").strip():
                results.append(prediction[0]["generated_text"].strip())
        return "\n".join(results)
