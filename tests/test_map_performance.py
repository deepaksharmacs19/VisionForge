import unittest

from unittest.mock import patch

from visionforge.schema import Detection
from visionforge.geometry import iou
from visionforge.map_evaluation import (
    evaluate_map,
    build_overlap_cache,
    group_annotations,
    match_ranked_predictions,
    DEFAULT_IOU_THRESHOLDS,
)


class MapPerformanceTest(unittest.TestCase):

    def setUp(self):

        self.truth = {
            "image.png": [
                Detection("person", 1.0, (0, 0, 100, 100)),
                Detection("person", 1.0, (20, 0, 100, 100)),
                Detection("person", 1.0, (300, 0, 100, 100)),
            ]
        }

        self.predictions = {
            "image.png": [
                Detection("person", 0.99, (0, 0, 100, 100)),
                Detection("person", 0.90, (10, 0, 100, 100)),
                Detection("person", 0.80, (300, 0, 70, 100)),
                Detection("person", 0.70, (500, 0, 100, 100)),
            ]
        }

    def test_overlap_cache_reduces_geometry_calls(self):

        with patch(
            "visionforge.map_evaluation.iou",
            wraps=iou,
        ) as measured:

            evaluate_map(self.predictions, self.truth)

            self.assertEqual(
                measured.call_count,
                4 * 3,
            )

    def test_cached_and_uncached_reports_equal(self):

        cached = evaluate_map(
            self.predictions,
            self.truth,
            include_curves=True,
        )

        with patch(
            "visionforge.map_evaluation.build_overlap_cache",
            return_value=None,
        ):

            uncached = evaluate_map(
                self.predictions,
                self.truth,
                include_curves=True,
            )

        self.assertEqual(cached, uncached)

    def test_all_threshold_matches_equal(self):

        predictions, truth = group_annotations(
            self.predictions,
            self.truth,
        )

        ranked = predictions["person"]
        targets = truth["person"]

        cache = build_overlap_cache(
            ranked,
            targets,
            0.5,
        )

        for threshold in DEFAULT_IOU_THRESHOLDS:

            with self.subTest(threshold=threshold):

                self.assertEqual(
                    match_ranked_predictions(
                        ranked,
                        targets,
                        threshold,
                        overlap_cache=cache,
                    ),
                    match_ranked_predictions(
                        ranked,
                        targets,
                        threshold,
                    ),
                )

    def test_disjoint_predictions_have_empty_cache(self):

        predictions = [
            (
                "image.png",
                0,
                Detection(
                    "person", 0.9, (500, 500, 10, 10)
                ),
            )
        ]

        truth = {
            "image.png": [
                Detection("person", 1.0, (0, 0, 10, 10))
            ]
        }

        self.assertEqual(
            build_overlap_cache(predictions, truth, 0.5),
            ((),),
        )

    def test_equal_overlap_preserves_annotation_order(self):

        predictions = [
            (
                "image.png",
                0,
                Detection("person", 0.9, (0, 0, 10, 10)),
            )
        ]

        truth = {
            "image.png": [
                Detection("person", 1.0, (0, 0, 10, 10)),
                Detection("person", 1.0, (0, 0, 10, 10)),
            ]
        }

        self.assertEqual(
            build_overlap_cache(
                predictions,
                truth,
                0.5,
            ),
            (((0, 1.0), (1, 1.0)),),
        )

    def test_cache_preserves_custom_threshold_results(self):

        thresholds = (0.1, 0.3, 0.7, 1.0)

        cached = evaluate_map(
            self.predictions,
            self.truth,
            thresholds=thresholds,
        )

        with patch(
            "visionforge.map_evaluation.build_overlap_cache",
            return_value=None,
        ):

            uncached = evaluate_map(
                self.predictions,
                self.truth,
                thresholds=thresholds,
            )

        self.assertEqual(cached, uncached)

    def test_empty_prediction_cache(self):

        self.assertEqual(
            build_overlap_cache([], {}, 0.5),
            (),
        )

    def test_threshold_matching_state_is_independent(self):

        first = evaluate_map(
            self.predictions,
            self.truth,
        )

        for index, threshold in enumerate(
            DEFAULT_IOU_THRESHOLDS
        ):

            separate = evaluate_map(
                self.predictions,
                self.truth,
                thresholds=[threshold],
            )

            self.assertEqual(
                first["per_threshold"][index],
                separate["per_threshold"][0],
            )


if __name__ == "__main__":
    unittest.main()
