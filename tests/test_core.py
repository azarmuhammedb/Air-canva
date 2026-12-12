"""Focused tests for Air Canvas core behavior."""

import unittest

import numpy as np

from modules.color_selector import ColorSelector
from modules.drawing_canvas import DrawingCanvas
from modules.handwriting_recognizer import HandwritingRecognizer


class ColorSelectorTests(unittest.TestCase):
    def test_selects_color_and_brush_toolbar_items(self):
        selector = ColorSelector()
        color_rect = selector.color_items[0][1]
        brush_rect = selector.brush_items[0][1]
        eraser_rect = selector.eraser_item[1]

        self.assertEqual(selector.select_at((color_rect[0], color_rect[1])), ("color", "Red"))
        self.assertEqual(selector.select_at((brush_rect[0], brush_rect[1])), ("brush", "Small"))
        self.assertEqual(selector.select_at((eraser_rect[0], eraser_rect[1])), ("eraser", "Eraser"))
        self.assertIsNone(selector.select_at((0, 0)))


class DrawingCanvasTests(unittest.TestCase):
    def test_draw_erase_and_clear(self):
        canvas = DrawingCanvas(100, 80)
        frame = np.zeros((80, 100, 3), dtype=np.uint8)

        canvas.draw((50, 40))
        drawn = canvas.overlay(frame)
        self.assertFalse(np.array_equal(drawn[40, 50], frame[40, 50]))
        self.assertEqual(canvas.image.shape, frame.shape)

        canvas.draw((50, 40), erasing=True)
        erased = canvas.overlay(frame)
        np.testing.assert_array_equal(erased[40, 50], frame[40, 50])

        canvas.draw((60, 40))
        canvas.set_eraser()
        canvas.draw((60, 40))
        self.assertTrue(canvas.eraser_enabled)
        np.testing.assert_array_equal(canvas.overlay(frame)[40, 60], frame[40, 60])
        canvas.set_color("Red")
        self.assertFalse(canvas.eraser_enabled)
        canvas.draw((70, 40))
        canvas.clear()
        np.testing.assert_array_equal(canvas.overlay(frame), frame)


class HandwritingSegmentationTests(unittest.TestCase):
    def test_separates_distinct_written_lines(self):
        binary = np.zeros((40, 20), dtype=np.uint8)
        binary[2:5, 3:10] = 255
        binary[25:28, 4:12] = 255

        self.assertEqual(
            HandwritingRecognizer._line_regions(binary),
            [(2, 5), (25, 28)],
        )


if __name__ == "__main__":
    unittest.main()
