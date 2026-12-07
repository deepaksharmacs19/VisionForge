"""Reproducible cached-versus-uncached mAP evaluation benchmark."""

import argparse
import json
import platform
import random
import statistics
import time

from unittest.mock import patch

from visionforge.schema import Detection
from visionforge.map_evaluation import evaluate_map


def create_dataset(image_count, objects, seed):

    generator = random.Random(seed)

    predictions = {}
    truth = {}

    labels = ("person", "car", "dog", "bicycle")

    for index in range(image_count):

        image_id = f"image_{index:06d}.png"

        targets = []
        detected = []

        for _ in range(objects):

            label = generator.choice(labels)

            x = generator.randint(0, 1000)
            y = generator.randint(0, 1000)

            width = generator.randint(20, 100)
            height = generator.randint(20, 100)

            box = (x, y, width, height)

            targets.append(
                Detection(label, 1.0, box)
            )

            if generator.random() < 0.85:

                predicted_box = (
                    x + generator.randint(-10, 10),
                    y + generator.randint(-10, 10),
                    width,
                    height,
                )

                detected.append(
                    Detection(
                        label,
                        generator.uniform(0.3, 1.0),
                        predicted_box,
                    )
                )

            if generator.random() < 0.15:

                detected.append(
                    Detection(label, 0.3, box)
                )

        for _ in range(objects // 4):

            detected.append(
                Detection(
                    generator.choice(labels),
                    generator.uniform(0.1, 0.8),
                    (
                        generator.randint(0, 1000),
                        generator.randint(0, 1000),
                        40,
                        40,
                    ),
                )
            )

        generator.shuffle(detected)

        truth[image_id] = targets
        predictions[image_id] = detected

    return predictions, truth


def run_uncached(predictions, truth):

    with patch(
        "visionforge.map_evaluation.build_overlap_cache",
        return_value=None,
    ):

        return evaluate_map(predictions, truth)


def run_cached(predictions, truth):

    return evaluate_map(predictions, truth)


def measure(function, predictions, truth):

    start = time.perf_counter()

    report = function(predictions, truth)

    elapsed = time.perf_counter() - start

    return report, elapsed


def benchmark(
    image_count=250,
    objects=20,
    repeats=3,
    seed=42,
):

    if not 1 <= image_count <= 10000:
        raise ValueError("Invalid image count")

    if not 1 <= objects <= 100:
        raise ValueError("Invalid objects per image")

    if image_count * objects > 200000:
        raise ValueError("Maximum 200000 ground-truth objects")

    if not 1 <= repeats <= 10:
        raise ValueError("Invalid repetition count")

    predictions, truth = create_dataset(
        image_count,
        objects,
        seed,
    )

    # Warm up and verify mathematical equivalence.

    reference = run_uncached(predictions, truth)

    if run_cached(predictions, truth) != reference:
        raise RuntimeError("Initial equivalence check failed")

    measurements = {
        "uncached": [],
        "cached": [],
    }

    functions = {
        "uncached": run_uncached,
        "cached": run_cached,
    }

    for index in range(repeats):

        # Alternate execution order to reduce systematic bias.

        order = (
            ("uncached", "cached")
            if index % 2 == 0
            else ("cached", "uncached")
        )

        for mode in order:

            report, elapsed = measure(
                functions[mode],
                predictions,
                truth,
            )

            if report != reference:
                raise RuntimeError(
                    f"Report equivalence failed: {mode}"
                )

            measurements[mode].append(elapsed)

    results = {}

    for mode, durations in measurements.items():

        median = statistics.median(durations)

        results[mode] = {
            "median_seconds": round(median, 6),
            "minimum_seconds": round(min(durations), 6),
            "maximum_seconds": round(max(durations), 6),
            "images_per_second": round(
                image_count / median, 2
            ),
        }

    uncached = statistics.median(measurements["uncached"])
    cached = statistics.median(measurements["cached"])

    return {
        "benchmark": "multi_threshold_map_evaluation",
        "python": platform.python_version(),
        "platform": platform.platform(),
        "seed": seed,
        "images": image_count,
        "ground_truth_objects": sum(
            len(rows) for rows in truth.values()
        ),
        "predictions": sum(
            len(rows) for rows in predictions.values()
        ),
        "thresholds": 10,
        "repeats": repeats,
        "report_equivalence": True,
        "results": results,
        "relative_speedup": round(uncached / cached, 3),
        "synthetic_metrics": {
            "map_50": reference["map_50"],
            "map_75": reference["map_75"],
            "map_50_95": reference["map_50_95"],
        },
    }


def main():

    parser = argparse.ArgumentParser(
        description=__doc__
    )

    parser.add_argument(
        "--images", type=int, default=250
    )

    parser.add_argument(
        "--objects", type=int, default=20
    )

    parser.add_argument(
        "--repeats", type=int, default=3
    )

    parser.add_argument(
        "--seed", type=int, default=42
    )

    args = parser.parse_args()

    report = benchmark(
        image_count=args.images,
        objects=args.objects,
        repeats=args.repeats,
        seed=args.seed,
    )

    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
