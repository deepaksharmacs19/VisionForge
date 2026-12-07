import unittest
from unittest.mock import Mock

import numpy as np
from PIL import Image

from visionforge.detector import YoloDetector


class DetectorContractTest(unittest.TestCase):

    def setUp(self):
        self.image = Image.new("RGB", (100, 100), (255, 0, 0))

    def make_detector(self, rows):
        detector = YoloDetector.__new__(YoloDetector)
        detector.np = np
        detector.cv2 = Mock()
        detector.net = Mock()
        detector.labels = ["person", "dog"]
        detector.output_layers = ["yolo"]

        detector.cv2.dnn.blobFromImage.return_value = np.zeros(
            (1, 3, 32, 32), dtype=np.float32
        )

        detector.net.forward.return_value = [
            np.asarray(rows, dtype=np.float32)
        ]

        return detector

    def test_rgb_channel_order(self):
        detector = self.make_detector([
            [.5, .5, .2, .2, .75, .60, .10]
        ])

        detector.detect(self.image, size=32)

        call = detector.cv2.dnn.blobFromImage.call_args

        self.assertFalse(call.kwargs["swapRB"])

        np.testing.assert_array_equal(
            call.args[0][0, 0], [255, 0, 0]
        )

    def test_confidence_is_not_multiplied_twice(self):
        detector = self.make_detector([
            [.5, .5, .2, .2, .75, .60, .10]
        ])

        results = detector.detect(self.image)

        self.assertEqual(len(results), 1)
        self.assertEqual(results[0].label, "person")
        self.assertAlmostEqual(results[0].confidence, .60)

    def test_confidence_threshold(self):
        detector = self.make_detector([
            [.5, .5, .2, .2, .90, .40, .10]
        ])

        self.assertEqual(
            detector.detect(self.image, confidence=.5), []
        )

    def test_exact_confidence_boundary(self):
        detector = self.make_detector([
            [.5, .5, .2, .2, .75, .50, .10]
        ])

        self.assertEqual(
            len(detector.detect(self.image, confidence=.5)), 1
        )

    def test_correct_class_selection(self):
        detector = self.make_detector([
            [.5, .5, .2, .2, .90, .20, .80]
        ])

        result = detector.detect(self.image)[0]

        self.assertEqual(result.label, "dog")
        self.assertAlmostEqual(result.confidence, .80)

    def test_bounding_box_mapping(self):
        detector = self.make_detector([
            [.5, .5, .2, .2, .90, .80, .10]
        ])

        result = detector.detect(self.image)[0]

        self.assertEqual(result.box, (40, 40, 20, 20))

    def test_invalid_output_shape(self):
        detector = self.make_detector([
            [.5, .5, .2]
        ])

        with self.assertRaisesRegex(ValueError, "output shape"):
            detector.detect(self.image)

    def test_model_label_count_mismatch(self):
        detector = self.make_detector([
            [.5, .5, .2, .2, .90, .80, .10, .05]
        ])

        with self.assertRaisesRegex(ValueError, "output shape"):
            detector.detect(self.image)

    def test_nonfinite_outputs(self):
        for value in [float("nan"), float("inf"), -float("inf")]:
            with self.subTest(value=value):
                detector = self.make_detector([
                    [.5, .5, .2, .2, .9, value, .1]
                ])

                with self.assertRaisesRegex(ValueError, "Non-finite"):
                    detector.detect(self.image)

    def test_invalid_class_scores(self):
        for score in [-.1, 1.1]:
            with self.subTest(score=score):
                detector = self.make_detector([
                    [.5, .5, .2, .2, .9, score, .1]
                ])

                with self.assertRaisesRegex(ValueError, "class scores"):
                    detector.detect(self.image)

    def test_invalid_objectness(self):
        detector = self.make_detector([
            [.5, .5, .2, .2, 1.5, .8, .1]
        ])

        with self.assertRaisesRegex(ValueError, "objectness"):
            detector.detect(self.image)

    def test_degenerate_boxes_are_ignored(self):
        detector = self.make_detector([
            [.5, .5, 0, .2, .90, .80, .10],
            [.5, .5, .2, -.1, .90, .80, .10]
        ])

        self.assertEqual(detector.detect(self.image), [])

    def test_singleton_batch_dimension(self):
        detector = self.make_detector([[
            [.5, .5, .2, .2, .90, .80, .10]
        ]])

        self.assertEqual(len(detector.detect(self.image)), 1)

    def test_empty_predictions(self):
        detector = self.make_detector(
            np.empty((0, 7), dtype=np.float32)
        )

        self.assertEqual(detector.detect(self.image), [])

    def test_class_aware_nms(self):
        detector = self.make_detector([
            [.5, .5, .2, .2, .95, .90, .10],
            [.5, .5, .2, .2, .90, .80, .10],
            [.5, .5, .2, .2, .90, .10, .85]
        ])

        results = detector.detect(self.image)

        self.assertEqual(len(results), 2)
        self.assertEqual(
            {item.label for item in results},
            {"person", "dog"}
        )

    def test_empty_model_labels(self):
        detector = self.make_detector(
            np.empty((0, 5), dtype=np.float32)
        )
        detector.labels = []

        with self.assertRaisesRegex(ValueError, "labels"):
            detector.detect(self.image)


if __name__ == "__main__":
    unittest.main()
