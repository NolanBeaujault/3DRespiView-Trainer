"""
Tests of the image preparation of scripts/check_model.py (the model itself needs the training image).

    python3 -m unittest discover -s tests -v

Needs numpy and Pillow; skipped without them.
"""

import os
import sys
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "scripts"))

try:
    import numpy as np
    import check_model
    HAVE_LIBS = True
except ImportError:
    HAVE_LIBS = False


@unittest.skipUnless(HAVE_LIBS, "numpy and Pillow are needed")
class LetterboxTest(unittest.TestCase):
    def test_portrait_image_gets_side_bands(self):
        grey = np.full((320, 200), 255, dtype=np.uint8)  # portrait, like the app's frames
        tensor, ratio, pad_left, pad_top = check_model.letterbox(grey, 640)
        self.assertEqual(tensor.shape, (1, 640, 640, 3))
        self.assertEqual((ratio, pad_left, pad_top), (2.0, 120.0, 0.0))
        self.assertEqual(tensor[0, 320, 0, 0], 0.0)    # black band on the left
        self.assertEqual(tensor[0, 320, 320, 0], 1.0)  # the image in the middle, scaled to 0-1

    def test_square_point_maps_back_to_the_image(self):
        _, ratio, pad_left, pad_top = check_model.letterbox(np.zeros((320, 200), dtype=np.uint8), 640)
        # The centre of the square is the centre of the image.
        self.assertEqual(((320 - pad_left) / ratio, (320 - pad_top) / ratio), (100.0, 160.0))

    def test_box_corners(self):
        corners = check_model.box_corners(10, 20, 4, 2, 0.0)
        self.assertEqual(corners, [(8, 19), (12, 19), (12, 21), (8, 21)])


if __name__ == "__main__":
    unittest.main()
