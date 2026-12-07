import math
import unittest

from visionforge.schema import Detection
from visionforge.map_evaluation import (
    DEFAULT_IOU_THRESHOLDS,
    evaluate_map,
    normalize_thresholds,
    precision_envelope,
    interpolated_ap,
    build_precision_recall,
)


def detection(box=(0, 0, 100, 100), confidence=0.9, label="person"):
    return Detection(label, confidence, box)


class MapEvaluationTest(unittest.TestCase):

    def evaluate(self, predictions, truth, **kwargs):
        return evaluate_map(
            {"image.png": predictions},
            {"image.png": truth},
            **kwargs,
        )

    def test_perfect_detection(self):
        report = self.evaluate([detection()], [detection()])

        self.assertEqual(report["map_50"], 1.0)
        self.assertEqual(report["map_75"], 1.0)
        self.assertEqual(report["map_50_95"], 1.0)

    def test_localization_sensitivity(self):
        report = self.evaluate(
            [detection((0, 0, 60, 100))],
            [detection()],
        )

        self.assertEqual(report["map_50"], 1.0)
        self.assertEqual(report["map_75"], 0.0)
        self.assertAlmostEqual(report["map_50_95"], 0.3)

    def test_no_predictions(self):
        report = self.evaluate([], [detection()])

        self.assertEqual(report["map"], 0.0)
        self.assertEqual(report["per_threshold"][0]["fn"], 1)

    def test_empty_annotations(self):
        report = self.evaluate([], [])

        self.assertIsNone(report["map"])
        self.assertEqual(report["evaluated_classes"], 0)

    def test_prediction_only_class(self):
        report = self.evaluate(
            [detection(label="car")],
            [detection()],
        )

        self.assertIsNone(report["per_class"]["car"]["ap"])
        self.assertEqual(report["map"], 0.0)
        self.assertEqual(report["per_threshold"][0]["fp"], 1)

    def test_duplicate_predictions(self):
        report = self.evaluate(
            [detection(confidence=0.9),
             detection(confidence=0.8),
             detection(confidence=0.7)],
            [detection()],
        )

        row = report["per_threshold"][0]

        self.assertEqual(row["tp"], 1)
        self.assertEqual(row["fp"], 2)
        self.assertEqual(row["fn"], 0)
        self.assertAlmostEqual(row["micro_precision"], 1 / 3)

    def test_false_positive_before_true_positive(self):
        report = self.evaluate(
            [detection((200, 200, 100, 100), 0.99),
             detection(confidence=0.8)],
            [detection()],
        )

        self.assertAlmostEqual(report["map_50"], 0.5)

    def test_false_positive_after_true_positive(self):
        report = self.evaluate(
            [detection(confidence=0.99),
             detection((200, 200, 100, 100), 0.8)],
            [detection()],
        )

        self.assertEqual(report["map_50"], 1.0)

    def test_partial_recall_interpolation(self):
        report = self.evaluate(
            [detection()],
            [detection(), detection((200, 200, 100, 100))],
        )

        self.assertAlmostEqual(report["map_50"], 51 / 101)

    def test_class_macro_average(self):
        report = self.evaluate(
            [detection()],
            [detection(), detection(label="car")],
        )

        self.assertEqual(report["map"], 0.5)

    def test_matching_never_crosses_image_boundaries(self):
        report = evaluate_map(
            {"a": [detection()], "b": []},
            {"a": [], "b": [detection()]},
        )

        self.assertEqual(report["map"], 0.0)
        self.assertEqual(report["per_threshold"][0]["fp"], 1)
        self.assertEqual(report["per_threshold"][0]["fn"], 1)

    def test_confidence_sorting(self):
        report = self.evaluate(
            [detection((200, 200, 100, 100), 0.1),
             detection(confidence=0.9)],
            [detection()],
            include_curves=True,
        )

        curve = report["per_class"]["person"]["thresholds"][0]["curve"]

        self.assertEqual(curve["confidence"], [0.9, 0.1])
        self.assertEqual(curve["matches"], [1, 0])

    def test_tie_breaking_is_deterministic(self):
        predictions = {
            "b": [detection(confidence=0.9)],
            "a": [detection(confidence=0.9)],
        }

        truth = {"a": [], "b": [detection()]}

        first = evaluate_map(predictions, truth)

        second = evaluate_map(
            dict(reversed(list(predictions.items()))),
            dict(reversed(list(truth.items()))),
        )

        self.assertEqual(first, second)
        self.assertAlmostEqual(first["map"], 0.5)

    def test_best_unmatched_ground_truth(self):
        report = self.evaluate(
            [detection(confidence=0.99),
             detection((10, 0, 100, 100), 0.8)],
            [detection(), detection((20, 0, 100, 100))],
        )

        self.assertEqual(report["per_threshold"][0]["tp"], 2)

    def test_threshold_boundary_inclusive(self):
        report = self.evaluate(
            [detection((0, 0, 50, 100))],
            [detection()],
        )

        self.assertEqual(report["map_50"], 1.0)
        self.assertEqual(report["map_75"], 0.0)

    def test_custom_thresholds(self):
        report = self.evaluate(
            [detection()], [detection()],
            thresholds=(0.75, 0.5),
        )

        self.assertEqual(report["iou_thresholds"], [0.5, 0.75])
        self.assertIsNone(report["map_50_95"])

    def test_standard_threshold_count(self):
        self.assertEqual(len(DEFAULT_IOU_THRESHOLDS), 10)
        self.assertEqual(DEFAULT_IOU_THRESHOLDS[0], 0.5)
        self.assertEqual(DEFAULT_IOU_THRESHOLDS[-1], 0.95)

    def test_invalid_thresholds(self):
        for value in (0, -0.1, 1.1, math.inf, math.nan, True, "0.5"):
            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    normalize_thresholds([value])

    def test_duplicate_thresholds_rejected(self):
        with self.assertRaises(ValueError):
            normalize_thresholds([0.5, 0.5])

    def test_empty_thresholds_rejected(self):
        with self.assertRaises(ValueError):
            normalize_thresholds([])

    def test_mismatched_image_ids(self):
        with self.assertRaises(ValueError):
            evaluate_map({"a": []}, {"b": []})

    def test_empty_dataset_rejected(self):
        with self.assertRaises(ValueError):
            evaluate_map({}, {})

    def test_invalid_annotation_type(self):
        with self.assertRaises(TypeError):
            self.evaluate([{"label": "person"}], [detection()])

    def test_precision_envelope(self):
        self.assertEqual(
            precision_envelope([0.2, 0.8, 0.4, 0.6]),
            [0.8, 0.8, 0.6, 0.6],
        )

    def test_empty_precision_recall(self):
        self.assertEqual(interpolated_ap([], []), 0.0)

    def test_invalid_precision_recall_lengths(self):
        with self.assertRaises(ValueError):
            interpolated_ap([1.0], [])

    def test_nonmonotonic_recall_rejected(self):
        with self.assertRaises(ValueError):
            interpolated_ap([1.0, 0.5], [0.8, 0.5])

    def test_invalid_precision_rejected(self):
        with self.assertRaises(ValueError):
            interpolated_ap([1.5], [1.0])

    def test_precision_recall_sequence(self):
        precision, recall = build_precision_recall([1, 0, 1], 2)

        self.assertEqual(precision, [1.0, 0.5, 2 / 3])
        self.assertEqual(recall, [0.5, 0.5, 1.0])

    def test_curves_are_optional(self):
        report = self.evaluate([detection()], [detection()])

        self.assertNotIn(
            "curve",
            report["per_class"]["person"]["thresholds"][0],
        )


if __name__ == "__main__":
    unittest.main()
