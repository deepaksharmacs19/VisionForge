import unittest
from unittest.mock import Mock

import numpy as np
from PIL import Image

from visionforge.detector import YoloDetector

try:
    import cv2
except ImportError:
    cv2 = None


@unittest.skipIf(cv2 is None, "OpenCV is not installed")
class OpenCVIntegrationTest(unittest.TestCase):

    def make_detector(self):
        detector = YoloDetector.__new__(YoloDetector)
        detector.cv2 = cv2
        detector.np = np
        detector.net = Mock()
        detector.labels = ["person"]
        detector.output_layers = ["yolo"]

        detector.net.forward.return_value = [
            np.empty((0, 6), dtype=np.float32)
        ]

        return detector

    def test_real_rgb_tensor(self):
        detector = self.make_detector()

        image = Image.new(
            "RGB", (32, 32), (255, 128, 0)
        )

        detector.detect(image, size=32)

        tensor = detector.net.setInput.call_args.args[0]

        self.assertEqual(tensor.shape, (1, 3, 32, 32))

        np.testing.assert_allclose(
            tensor[0, :, 0, 0],
            [1.0, 128 / 255.0, 0.0],
            atol=1e-6
        )

    def test_real_preprocessing_grayscale_image(self):
        detector = self.make_detector()

        image = Image.new("L", (64, 48), 128)

        detector.detect(image, size=32)

        tensor = detector.net.setInput.call_args.args[0]

        self.assertEqual(tensor.shape, (1, 3, 32, 32))

        np.testing.assert_allclose(
            tensor,
            128 / 255.0,
            atol=1e-6
        )


if __name__ == "__main__":
    unittest.main()
