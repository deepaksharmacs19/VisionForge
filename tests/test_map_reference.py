"""Independent numerical oracle for object detection evaluation."""

import random
import unittest

from fractions import Fraction

from visionforge.schema import Detection
from visionforge.map_evaluation import evaluate_map


def pixel_set(box):
    x, y, width, height = box

    return {
        (column, row)
        for column in range(x, x + width)
        for row in range(y, y + height)
    }


def reference_iou(first, second):
    left = pixel_set(first)
    right = pixel_set(second)

    return Fraction(
        len(left & right),
        len(left | right),
    )


def reference_evaluate(predictions, truth, label, threshold):
    remaining = {
        image_id: [
            (index, detection)
            for index, detection in enumerate(rows)
            if detection.label == label
        ]
        for image_id, rows in truth.items()
    }

    total_truth = sum(
        len(rows) for rows in remaining.values()
    )

    candidates = [
        (image_id, index, prediction)
        for image_id, rows in predictions.items()
        for index, prediction in enumerate(rows)
        if prediction.label == label
    ]

    candidates = sorted(
        candidates,
        key=lambda item: (
            -item[2].confidence,
            item[0],
            item[1],
        ),
    )

    tp = 0
    fp = 0
    points = []

    for image_id, _, prediction in candidates:

        overlaps = [
            (
                reference_iou(prediction.box, target.box),
                index,
            )
            for index, target in remaining[image_id]
        ]

        qualifying = [
            (overlap, index)
            for overlap, index in overlaps
            if float(overlap) >= threshold
        ]

        if qualifying:
            _, selected = max(
                qualifying,
                key=lambda item: (item[0], -item[1]),
            )

            remaining[image_id] = [
                (index, target)
                for index, target in remaining[image_id]
                if index != selected
            ]

            tp += 1

        else:
            fp += 1

        precision = Fraction(tp, tp + fp)
        recall = Fraction(tp, total_truth) if total_truth else 0

        points.append((recall, precision))

    if total_truth:
        samples = []

        for index in range(101):

            recall_threshold = Fraction(index, 100)

            eligible = [
                precision
                for recall, precision in points
                if recall >= recall_threshold
            ]

            samples.append(max(eligible, default=0))

        ap = float(sum(samples) / 101)

    else:
        ap = None

    return {
        "ap": ap,
        "tp": tp,
        "fp": fp,
        "fn": total_truth - tp,
    }


def random_box(generator):
    return (
        generator.randint(-3, 20),
        generator.randint(-3, 20),
        generator.randint(3, 12),
        generator.randint(3, 12),
    )


def make_dataset(seed):
    generator = random.Random(seed)

    labels = ("person", "car", "dog")

    truth = {}
    predictions = {}

    for index in range(5):

        image_id = f"image_{index}"

        targets = [
            Detection(
                generator.choice(labels),
                1.0,
                random_box(generator),
            )
            for _ in range(generator.randint(0, 6))
        ]

        detected = []

        for target in targets:

            if generator.random() < 0.25:
                continue

            x, y, width, height = target.box

            box = (
                x + generator.randint(-2, 2),
                y + generator.randint(-2, 2),
                width,
                height,
            )

            detected.append(
                Detection(
                    target.label,
                    generator.randint(1, 10) / 10,
                    box,
                )
            )

            if generator.random() < 0.3:
                detected.append(
                    Detection(target.label, 0.4, box)
                )

        for _ in range(generator.randint(0, 5)):
            detected.append(
                Detection(
                    generator.choice(labels),
                    generator.randint(1, 10) / 10,
                    random_box(generator),
                )
            )

        generator.shuffle(detected)

        truth[image_id] = targets
        predictions[image_id] = detected

    return predictions, truth


class IndependentReferenceTest(unittest.TestCase):

    def test_reference_iou_identical_boxes(self):
        self.assertEqual(
            reference_iou((0, 0, 5, 5), (0, 0, 5, 5)),
            1,
        )

    def test_reference_iou_partial_overlap(self):
        self.assertEqual(
            reference_iou((0, 0, 10, 10), (0, 0, 5, 10)),
            Fraction(1, 2),
        )

    def test_reference_iou_disjoint_boxes(self):
        self.assertEqual(
            reference_iou((0, 0, 5, 5), (10, 10, 5, 5)),
            0,
        )

    def test_randomized_differential_evaluation(self):

        for seed in range(100):

            with self.subTest(seed=seed):

                predictions, truth = make_dataset(seed)

                report = evaluate_map(
                    predictions,
                    truth,
                    include_curves=True,
                )

                for label, record in report["per_class"].items():

                    for row in record["thresholds"]:

                        expected = reference_evaluate(
                            predictions,
                            truth,
                            label,
                            row["iou_threshold"],
                        )

                        for key in ("tp", "fp", "fn"):
                            self.assertEqual(
                                row[key],
                                expected[key],
                            )

                        if expected["ap"] is None:
                            self.assertIsNone(row["ap"])

                        else:
                            self.assertAlmostEqual(
                                row["ap"],
                                expected["ap"],
                                places=12,
                            )

    def test_dataset_order_invariance(self):

        for seed in range(20):

            predictions, truth = make_dataset(seed)

            first = evaluate_map(predictions, truth)

            second = evaluate_map(
                dict(reversed(list(predictions.items()))),
                dict(reversed(list(truth.items()))),
            )

            self.assertEqual(first, second)

    def test_coordinate_translation_invariance(self):

        def translate(dataset):

            return {
                image_id: [
                    Detection(
                        detection.label,
                        detection.confidence,
                        (
                            detection.box[0] + 100,
                            detection.box[1] - 100,
                            detection.box[2],
                            detection.box[3],
                        ),
                    )
                    for detection in rows
                ]
                for image_id, rows in dataset.items()
            }

        for seed in range(20):

            predictions, truth = make_dataset(seed)

            original = evaluate_map(predictions, truth)

            transformed = evaluate_map(
                translate(predictions),
                translate(truth),
            )

            self.assertEqual(original, transformed)

    def test_confidence_rank_preserving_transformation(self):

        for seed in range(20):

            predictions, truth = make_dataset(seed)

            transformed = {
                image_id: [
                    Detection(
                        detection.label,
                        detection.confidence ** 2,
                        detection.box,
                    )
                    for detection in rows
                ]
                for image_id, rows in predictions.items()
            }

            self.assertEqual(
                evaluate_map(predictions, truth),
                evaluate_map(transformed, truth),
            )

    def test_metric_bounds(self):

        for seed in range(20):

            predictions, truth = make_dataset(seed)

            report = evaluate_map(predictions, truth)

            for row in report["per_threshold"]:

                if row["map"] is not None:
                    self.assertGreaterEqual(row["map"], 0)
                    self.assertLessEqual(row["map"], 1)

                self.assertGreaterEqual(row["tp"], 0)
                self.assertGreaterEqual(row["fp"], 0)
                self.assertGreaterEqual(row["fn"], 0)


if __name__ == "__main__":
    unittest.main()
