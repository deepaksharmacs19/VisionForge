import math
import unittest

from visionforge.schema import Detection
from visionforge.fusion import (
    fuse_detections,
    weighted_box_fusion,
    FusionCluster,
)


def detection(box=(0, 0, 100, 100), confidence=0.9, label="car"):

    return Detection(label, confidence, box)


class FusionTest(unittest.TestCase):

    def test_nms_removes_duplicates(self):

        results = fuse_detections([
            detection(confidence=0.95),
            detection(confidence=0.8),
        ])

        self.assertEqual(len(results), 1)
        self.assertEqual(results[0].confidence, 0.95)

    def test_nms_preserves_different_classes(self):

        results = fuse_detections([
            detection(label="car"),
            detection(label="person"),
        ])

        self.assertEqual(len(results), 2)

    def test_weighted_coordinates(self):

        results = weighted_box_fusion([
            detection((0, 0, 100, 100), 0.9),
            detection((10, 0, 100, 100), 0.6),
        ])

        self.assertEqual(len(results), 1)
        self.assertEqual(results[0].box, (4, 0, 100, 100))

    def test_wbf_preserves_maximum_confidence(self):

        results = weighted_box_fusion([
            detection(confidence=0.95),
            detection(confidence=0.7),
        ])

        self.assertEqual(results[0].confidence, 0.95)

    def test_wbf_does_not_merge_different_classes(self):

        results = weighted_box_fusion([
            detection(label="car"),
            detection(label="person"),
        ])

        self.assertEqual(len(results), 2)

    def test_disjoint_boxes_preserved(self):

        results = weighted_box_fusion([
            detection(),
            detection((300, 300, 100, 100)),
        ])

        self.assertEqual(len(results), 2)

    def test_empty_inputs(self):

        for method in ("nms", "wbf"):

            self.assertEqual(
                fuse_detections([], method=method),
                [],
            )

    def test_single_detection_unchanged(self):

        original = detection()

        for method in ("nms", "wbf"):

            self.assertEqual(
                fuse_detections([original], method=method),
                [original],
            )

    def test_zero_confidence_fusion(self):

        results = weighted_box_fusion([
            detection((0, 0, 100, 100), 0),
            detection((10, 0, 100, 100), 0),
        ])

        self.assertEqual(results[0].box, (5, 0, 100, 100))
        self.assertEqual(results[0].confidence, 0)

    def test_confidence_ordering(self):

        predictions = [
            detection((0, 0, 10, 10), 0.3),
            detection((100, 0, 10, 10), 0.9),
            detection((200, 0, 10, 10), 0.6),
        ]

        for method in ("nms", "wbf"):

            results = fuse_detections(
                predictions,
                method=method,
            )

            self.assertEqual(
                [item.confidence for item in results],
                [0.9, 0.6, 0.3],
            )

    def test_invalid_fusion_thresholds(self):

        for threshold in (
            0, -0.1, 1.1, math.nan, math.inf, True
        ):

            with self.subTest(threshold=threshold):

                with self.assertRaises(ValueError):

                    fuse_detections(
                        [],
                        threshold=threshold,
                    )

    def test_candidate_limit_enforced(self):

        for method in ("nms", "wbf"):

            with self.assertRaises(ValueError):

                fuse_detections(
                    [detection()] * 4,
                    method=method,
                    max_candidates=3,
                )

    def test_invalid_fusion_method(self):

        with self.assertRaises(ValueError):

            fuse_detections([], method="invalid")

    def test_cluster_rejects_class_mismatch(self):

        cluster = FusionCluster("car")

        with self.assertRaises(ValueError):

            cluster.add(detection(label="person"))

    def test_deterministic_equal_confidence(self):

        predictions = [
            detection((0, 0, 100, 100)),
            detection((10, 0, 100, 100)),
            detection((300, 0, 100, 100)),
        ]

        first = weighted_box_fusion(predictions)

        for _ in range(10):

            self.assertEqual(
                weighted_box_fusion(predictions),
                first,
            )


if __name__ == "__main__":
    unittest.main()
