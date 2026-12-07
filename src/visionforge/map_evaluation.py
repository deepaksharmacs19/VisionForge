"""Confidence-ranked, multi-threshold object detection evaluation."""

from bisect import bisect_left
from collections import defaultdict
from math import isfinite, fsum
from statistics import mean

from .geometry import iou
from .schema import Detection


DEFAULT_IOU_THRESHOLDS = tuple(
    value / 100 for value in range(50, 100, 5)
)

RECALL_POINTS = tuple(
    value / 100 for value in range(101)
)


def normalize_thresholds(thresholds):
    values = []

    for threshold in thresholds:
        if isinstance(threshold, bool):
            raise ValueError("Boolean thresholds are unsupported")

        if not isinstance(threshold, (int, float)):
            raise ValueError("IoU thresholds must be numeric")

        threshold = float(threshold)

        if not isfinite(threshold) or not 0 < threshold <= 1:
            raise ValueError(
                "IoU thresholds must be in (0, 1]"
            )

        values.append(threshold)

    if not values:
        raise ValueError("At least one IoU threshold is required")

    if len(set(values)) != len(values):
        raise ValueError("Duplicate IoU thresholds")

    return tuple(sorted(values))


def validate_datasets(predictions, truth):
    if not isinstance(predictions, dict):
        raise TypeError("Predictions must be a dictionary")

    if not isinstance(truth, dict):
        raise TypeError("Ground truth must be a dictionary")

    if not truth:
        raise ValueError("Dataset must contain at least one image")

    for dataset in (predictions, truth):
        for image_id, detections in dataset.items():

            if not isinstance(image_id, str) or not image_id:
                raise ValueError("Invalid image identifier")

            if not isinstance(detections, (list, tuple)):
                raise TypeError(
                    "Image annotations must be a sequence"
                )

            for detection in detections:
                if not isinstance(detection, Detection):
                    raise TypeError(
                        "Expected Detection instances"
                    )

                if not isfinite(detection.confidence):
                    raise ValueError("Nonfinite confidence")

                if not 0 <= detection.confidence <= 1:
                    raise ValueError("Confidence outside [0, 1]")

                if any(
                    not isfinite(value)
                    for value in detection.box
                ):
                    raise ValueError(
                        "Nonfinite bounding-box coordinates"
                    )

    if set(predictions) != set(truth):
        raise ValueError(
            "Prediction and ground-truth image IDs differ"
        )


def precision_envelope(precision):
    """Return the monotonically nonincreasing precision envelope."""
    envelope = [0.0] * len(precision)
    best = 0.0

    for index in range(len(precision) - 1, -1, -1):
        best = max(best, precision[index])
        envelope[index] = best

    return envelope


def interpolated_ap(precision, recall):
    """Calculate 101-point interpolated average precision."""

    if len(precision) != len(recall):
        raise ValueError(
            "Precision and recall lengths must match"
        )

    for value in (*precision, *recall):
        if not isfinite(value) or not 0 <= value <= 1:
            raise ValueError(
                "Precision and recall must be in [0, 1]"
            )

    if any(
        left > right
        for left, right in zip(recall, recall[1:])
    ):
        raise ValueError("Recall must be nondecreasing")

    if not precision:
        return 0.0

    envelope = precision_envelope(precision)
    samples = []

    for recall_point in RECALL_POINTS:
        index = bisect_left(recall, recall_point)

        if index < len(envelope):
            samples.append(envelope[index])
        else:
            samples.append(0.0)

    return fsum(samples) / len(RECALL_POINTS)


def group_annotations(predictions, truth):
    """Group detections by label and image."""

    truth_by_class = defaultdict(
        lambda: defaultdict(list)
    )

    predictions_by_class = defaultdict(list)

    for image_id in sorted(truth):
        for detection in truth[image_id]:
            truth_by_class[detection.label][image_id].append(
                detection
            )

        for index, detection in enumerate(
            predictions[image_id]
        ):
            predictions_by_class[detection.label].append(
                (image_id, index, detection)
            )

    for ranked in predictions_by_class.values():
        ranked.sort(
            key=lambda item: (
                -item[2].confidence,
                item[0],
                item[1],
            )
        )

    return predictions_by_class, truth_by_class


def build_overlap_cache(
    ranked_predictions,
    ground_truth,
    minimum_threshold,
):
    """Compute qualifying overlaps once for all thresholds."""

    cache = []

    for image_id, _, detection in ranked_predictions:

        candidates = []

        for index, target in enumerate(
            ground_truth.get(image_id, ())
        ):
            overlap = iou(detection.box, target.box)

            if overlap >= minimum_threshold:
                candidates.append((index, overlap))

        candidates.sort(
            key=lambda item: (-item[1], item[0])
        )

        cache.append(tuple(candidates))

    return tuple(cache)


def match_ranked_predictions(
    ranked_predictions,
    ground_truth,
    threshold,
    *,
    overlap_cache=None,
):
    """Match each prediction to an unmatched truth of the same image."""

    if overlap_cache is not None:
        matched = defaultdict(set)
        matches = []

        for (image_id, _, _), candidates in zip(
            ranked_predictions,
            overlap_cache,
        ):
            selected = None

            for index, overlap in candidates:

                if overlap < threshold:
                    break

                if index not in matched[image_id]:
                    selected = index
                    break

            if selected is None:
                matches.append(0)
            else:
                matched[image_id].add(selected)
                matches.append(1)

        return matches

    matched = defaultdict(set)
    matches = []

    for image_id, _, detection in ranked_predictions:

        candidates = ground_truth.get(image_id, ())

        best_index = None
        best_overlap = -1.0

        for index, target in enumerate(candidates):

            if index in matched[image_id]:
                continue

            overlap = iou(detection.box, target.box)

            if (
                overlap >= threshold
                and overlap > best_overlap
            ):
                best_index = index
                best_overlap = overlap

        if best_index is None:
            matches.append(0)

        else:
            matched[image_id].add(best_index)
            matches.append(1)

    return matches


def build_precision_recall(matches, ground_truth_count):
    """Build cumulative precision and recall arrays."""

    if ground_truth_count < 0:
        raise ValueError("Negative ground-truth count")

    precision = []
    recall = []

    true_positives = 0
    false_positives = 0

    for match in matches:

        if match not in (0, 1):
            raise ValueError("Invalid match indicator")

        if match:
            true_positives += 1
        else:
            false_positives += 1

        if true_positives > ground_truth_count:
            raise ValueError(
                "True positives exceed ground-truth count"
            )

        precision.append(
            true_positives
            / (true_positives + false_positives)
        )

        recall.append(
            true_positives / ground_truth_count
            if ground_truth_count else 0.0
        )

    return precision, recall


def evaluate_class_threshold(
    ranked_predictions,
    ground_truth,
    threshold,
    *,
    include_curves=False,
    overlap_cache=None,
):
    ground_truth_count = sum(
        len(rows) for rows in ground_truth.values()
    )

    matches = match_ranked_predictions(
        ranked_predictions,
        ground_truth,
        threshold,
        overlap_cache=overlap_cache,
    )

    precision, recall = build_precision_recall(
        matches,
        ground_truth_count,
    )

    tp = sum(matches)
    fp = len(matches) - tp
    fn = ground_truth_count - tp

    final_precision = precision[-1] if precision else 0.0
    final_recall = recall[-1] if recall else 0.0

    result = {
        "iou_threshold": threshold,
        "ap": (
            interpolated_ap(precision, recall)
            if ground_truth_count else None
        ),
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "precision": final_precision,
        "recall": final_recall,
        "f1": (
            2 * final_precision * final_recall
            / (final_precision + final_recall)
            if final_precision + final_recall
            else 0.0
        ),
    }

    if include_curves:
        result["curve"] = {
            "confidence": [
                item[2].confidence
                for item in ranked_predictions
            ],
            "precision": precision,
            "recall": recall,
            "interpolated_precision": (
                precision_envelope(precision)
            ),
            "matches": matches,
        }

    return result


def mean_defined(values):
    values = [
        value for value in values
        if value is not None
    ]

    return mean(values) if values else None


def metric_at_threshold(rows, threshold, key):
    for row in rows:
        if row["iou_threshold"] == threshold:
            return row[key]

    return None


def standard_threshold_mean(rows, key):
    by_threshold = {
        row["iou_threshold"]: row[key]
        for row in rows
    }

    if not all(
        threshold in by_threshold
        for threshold in DEFAULT_IOU_THRESHOLDS
    ):
        return None

    return mean_defined(
        by_threshold[threshold]
        for threshold in DEFAULT_IOU_THRESHOLDS
    )


def evaluate_map(
    predictions,
    truth,
    thresholds=DEFAULT_IOU_THRESHOLDS,
    *,
    include_curves=False,
):
    """Evaluate class-wise AP and dataset-level mean AP.

    Classes without ground truth have undefined AP and are
    excluded from macro averaging. Their false positives
    remain visible in the report.

    This is COCO-style interpolation, not a complete
    implementation of the official COCO evaluation protocol.
    """

    thresholds = normalize_thresholds(thresholds)

    validate_datasets(predictions, truth)

    grouped_predictions, grouped_truth = group_annotations(
        predictions,
        truth,
    )

    labels = sorted(
        set(grouped_predictions) | set(grouped_truth)
    )

    per_class = {}

    for label in labels:

        ranked = grouped_predictions.get(label, [])
        targets = grouped_truth.get(label, {})

        overlap_cache = build_overlap_cache(
            ranked,
            targets,
            thresholds[0],
        )

        rows = [
            evaluate_class_threshold(
                ranked,
                targets,
                threshold,
                include_curves=include_curves,
                overlap_cache=overlap_cache,
            )
            for threshold in thresholds
        ]

        per_class[label] = {
            "ground_truth_count": sum(
                len(items)
                for items in targets.values()
            ),
            "prediction_count": len(ranked),
            "ap": mean_defined(
                row["ap"] for row in rows
            ),
            "ap_50": metric_at_threshold(
                rows, 0.5, "ap"
            ),
            "ap_75": metric_at_threshold(
                rows, 0.75, "ap"
            ),
            "ap_50_95": standard_threshold_mean(
                rows, "ap"
            ),
            "thresholds": rows,
        }

    per_threshold = []

    for index, threshold in enumerate(thresholds):

        rows = [
            record["thresholds"][index]
            for record in per_class.values()
        ]

        tp = sum(row["tp"] for row in rows)
        fp = sum(row["fp"] for row in rows)
        fn = sum(row["fn"] for row in rows)

        per_threshold.append({
            "iou_threshold": threshold,
            "map": mean_defined(
                row["ap"] for row in rows
            ),
            "tp": tp,
            "fp": fp,
            "fn": fn,
            "micro_precision": (
                tp / (tp + fp)
                if tp + fp else 0.0
            ),
            "micro_recall": (
                tp / (tp + fn)
                if tp + fn else 0.0
            ),
        })

    return {
        "metric": "101-point interpolated AP",
        "images": len(truth),
        "iou_thresholds": list(thresholds),
        "recall_points": len(RECALL_POINTS),
        "classes": len(labels),
        "evaluated_classes": sum(
            record["ground_truth_count"] > 0
            for record in per_class.values()
        ),
        "map": mean_defined(
            row["map"] for row in per_threshold
        ),
        "map_50": metric_at_threshold(
            per_threshold, 0.5, "map"
        ),
        "map_75": metric_at_threshold(
            per_threshold, 0.75, "map"
        ),
        "map_50_95": standard_threshold_mean(
            per_threshold, "map"
        ),
        "per_threshold": per_threshold,
        "per_class": per_class,
    }
