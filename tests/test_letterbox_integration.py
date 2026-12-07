import unittest
from unittest.mock import Mock, patch

import numpy as np
from PIL import Image

from visionforge.detector import YoloDetector
from visionforge.cli import parser, _detector

try:
    import cv2
except ImportError:
    cv2 = None


@unittest.skipIf(cv2 is None, "OpenCV is not installed")
class LetterboxIntegrationTest(unittest.TestCase):

    def make_detector(self, rows, mode="letterbox"):
        detector = YoloDetector.__new__(YoloDetector)

        detector.cv2 = cv2
        detector.np = np
        detector.net = Mock()
        detector.labels = ["person"]
        detector.output_layers = ["yolo"]
        detector.preprocessing = mode

        detector.net.forward.return_value = [
            np.asarray(rows, dtype=np.float32).reshape(-1, 6)
        ]

        return detector

    def test_actual_letterbox_tensor(self):
        image = Image.new("RGB", (200, 100), "white")
        detector = self.make_detector([])

        detector.detect(image, size=416)

        tensor = detector.net.setInput.call_args.args[0]

        self.assertEqual(tensor.shape, (1, 3, 416, 416))

        np.testing.assert_allclose(
            tensor[0, :, 0, 0],
            114 / 255.0,
            atol=1e-6
        )

        np.testing.assert_allclose(
            tensor[0, :, 208, 208],
            1.0,
            atol=1e-6
        )

    def test_landscape_coordinate_reconstruction(self):
        image = Image.new("RGB", (200, 100))

        detector = self.make_detector([
            [.5, .5, .2, .1, 1.0, .9]
        ])

        results = detector.detect(image)

        self.assertEqual(len(results), 1)
        self.assertEqual(results[0].box, (80, 40, 40, 20))

    def test_portrait_coordinate_reconstruction(self):
        image = Image.new("RGB", (100, 200))

        detector = self.make_detector([
            [.5, .5, .1, .2, 1.0, .9]
        ])

        results = detector.detect(image)

        self.assertEqual(len(results), 1)
        self.assertEqual(results[0].box, (40, 80, 20, 40))

    def test_padding_only_detection_discarded(self):
        image = Image.new("RGB", (200, 100))

        detector = self.make_detector([
            [.5, .1, .1, .1, 1.0, .9]
        ])

        self.assertEqual(detector.detect(image), [])

    def test_partial_padding_overlap_clipped(self):
        image = Image.new("RGB", (200, 100))

        detector = self.make_detector([
            [.5, .25, .2, .2, 1.0, .9]
        ])

        result = detector.detect(image)[0]

        self.assertEqual(result.box, (80, 0, 40, 20))

    def test_stretch_mode_backward_compatibility(self):
        image = Image.new("RGB", (200, 100))

        detector = self.make_detector([
            [.5, .5, .2, .2, 1.0, .9]
        ], mode="stretch")

        result = detector.detect(image)[0]

        self.assertEqual(result.box, (80, 40, 40, 20))

    def test_nms_after_coordinate_reconstruction(self):
        image = Image.new("RGB", (200, 100))

        detector = self.make_detector([
            [.5, .5, .2, .1, 1.0, .9],
            [.5, .5, .2, .1, 1.0, .8]
        ])

        results = detector.detect(image)

        self.assertEqual(len(results), 1)
        self.assertAlmostEqual(results[0].confidence, .9)


class PreprocessingCLITest(unittest.TestCase):

    def test_default_mode_preserves_existing_behavior(self):
        args = parser().parse_args([
            "annotate", "image.png",
            "--output", "result.png"
        ])

        self.assertEqual(args.preprocessing, "stretch")

    def test_annotate_letterbox_option(self):
        args = parser().parse_args([
            "annotate", "image.png",
            "--output", "result.png",
            "--preprocessing", "letterbox"
        ])

        self.assertEqual(args.preprocessing, "letterbox")

    def test_batch_letterbox_option(self):
        args = parser().parse_args([
            "batch", "images",
            "--output-dir", "output",
            "--preprocessing", "letterbox"
        ])

        self.assertEqual(args.preprocessing, "letterbox")

    def test_check_image_letterbox_option(self):
        args = parser().parse_args([
            "check-image", "image.png",
            "--expect-label", "person",
            "--preprocessing", "letterbox"
        ])

        self.assertEqual(args.preprocessing, "letterbox")

    def test_detector_receives_selected_mode(self):
        args = parser().parse_args([
            "annotate", "image.png",
            "--output", "result.png",
            "--preprocessing", "letterbox"
        ])

        with patch("visionforge.detector.YoloDetector") as constructor:
            _detector(args)

        self.assertEqual(
            constructor.call_args.kwargs["preprocessing"],
            "letterbox"
        )

    def test_invalid_preprocessing_mode(self):
        with self.assertRaises(SystemExit):
            parser().parse_args([
                "annotate", "image.png",
                "--output", "result.png",
                "--preprocessing", "unsupported"
            ])


if __name__ == "__main__":
    unittest.main()
