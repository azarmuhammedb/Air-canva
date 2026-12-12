"""Toolbar item layout and coordinate hit-testing."""

from config import BRUSH_SIZES, COLOR_SWATCH_GAP, COLOR_SWATCH_SIZE, COLOR_SWATCH_START, COLORS


class ColorSelector:
    """Lay out color swatches, brush sizes, and the eraser tool."""

    def __init__(self) -> None:
        self.color_items: list[tuple[str, tuple[int, int, int, int]]] = []
        self.brush_items: list[tuple[str, tuple[int, int, int, int]]] = []
        x, y = COLOR_SWATCH_START
        width, height = COLOR_SWATCH_SIZE
        for index, name in enumerate(COLORS):
            left = x + index * (width + COLOR_SWATCH_GAP)
            self.color_items.append((name, (left, y, left + width, y + height)))

        brush_x = x + len(COLORS) * (width + COLOR_SWATCH_GAP) + 10
        brush_width = 78
        brush_gap = 8
        for index, name in enumerate(BRUSH_SIZES):
            left = brush_x + index * (brush_width + brush_gap)
            self.brush_items.append((name, (left, y, left + brush_width, y + height)))

        eraser_left = brush_x + len(BRUSH_SIZES) * (brush_width + brush_gap)
        self.eraser_item = ("Eraser", (eraser_left, y, eraser_left + 80, y + height))

    @staticmethod
    def _contains(rect: tuple[int, int, int, int], point: tuple[int, int]) -> bool:
        x1, y1, x2, y2 = rect
        return x1 <= point[0] < x2 and y1 <= point[1] < y2

    def select_at(self, point: tuple[int, int]) -> tuple[str, str] | None:
        """Return the toolbar item at a pixel coordinate, if any."""
        for name, rect in self.color_items:
            if self._contains(rect, point):
                return "color", name
        for name, rect in self.brush_items:
            if self._contains(rect, point):
                return "brush", name
        name, rect = self.eraser_item
        if self._contains(rect, point):
            return "eraser", name
        return None
