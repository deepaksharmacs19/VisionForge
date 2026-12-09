"""Controlled small-object and tiled inference workload benchmark."""

import argparse
import json
import platform
import statistics
import time

from PIL import Image, ImageDraw

from visionforge.schema import Detection
from visionforge.evaluation import evaluate
from visionforge.tiled_detector import (
    TiledDetector,
    TiledInferenceOptions,
)


MARKERS = (
    ("red", "R", (255, 0, 0), (100, 100, 15, 15)),
    ("green", "G", (0, 255, 0), (650, 650, 15, 15)),
    ("blue", "B", (0, 0, 255), (1400, 1000, 15, 15)),
)


class SyntheticResizeDetector:
    """Detect colored markers after resizing to network dimensions.

    This intentionally simplified detector demonstrates resolution
    loss. It does not simulate trained YOLO model accuracy.
    """

    def __init__(self, minimum_pixels=8):

        self.minimum_pixels = minimum_pixels
        self.calls = 0

    def detect(
        self,
        image,
        confidence=0.5,
        nms=0.4,
        size=416,
    ):

        self.calls += 1

        width, height = image.size
        results = []

        with image.resize(
            (size, size),
            Image.Resampling.NEAREST,
        ) as resized:

            for label, channel, _, _ in MARKERS:

                with resized.getchannel(channel) as mask:
                    bounds = mask.getbbox()

                if bounds is None:
                    continue

                left, top, right, bottom = bounds

                if (
                    right - left < self.minimum_pixels
                    or bottom - top < self.minimum_pixels
                ):
                    continue

                x1 = round(left * width / size)
                y1 = round(top * height / size)
                x2 = round(right * width / size)
                y2 = round(bottom * height / size)

                if x2 <= x1 or y2 <= y1:
                    continue

                if confidence <= 0.95:

                    results.append(
                        Detection(
                            label,
                            0.95,
                            (x1, y1, x2 - x1, y2 - y1),
                        )
                    )

        return results


def create_fixture():

    image = Image.new(
        "RGB",
        (1600, 1200),
        (0, 0, 0),
    )

    draw = ImageDraw.Draw(image)

    truth = []

    for label, _, color, box in MARKERS:

        x, y, width, height = box

        draw.rectangle(
            (
                x,
                y,
                x + width - 1,
                y + height - 1,
            ),
            fill=color,
        )

        truth.append(
            Detection(label, 1.0, box)
        )

    return image, truth


def create_detector(mode):

    backend = SyntheticResizeDetector()

    if mode == "baseline":
        return backend, backend

    options = {
        "tile_width": 400,
        "tile_height": 400,
        "overlap": 0.25,
        "fusion_method": "nms",
    }

    if mode == "multiscale":

        options.update({
            "inference_sizes": (320, 416),
            "include_full_image": True,
        })

    return (
        backend,
        TiledDetector(
            backend,
            TiledInferenceOptions(**options),
        ),
    )


def run_case(mode, image, truth, repeats):

    durations = []

    expected_predictions = None
    expected_calls = None

    for _ in range(repeats):

        backend, detector = create_detector(mode)

        start = time.perf_counter()

        predictions = detector.detect(
            image,
            size=320,
        )

        elapsed = time.perf_counter() - start

        durations.append(elapsed)

        serialized = [
            item.to_dict()
            for item in predictions
        ]

        if expected_predictions is None:

            expected_predictions = serialized
            expected_calls = backend.calls

        elif (
            serialized != expected_predictions
            or backend.calls != expected_calls
        ):
            raise RuntimeError(
                "Non-deterministic benchmark result"
            )

    metrics = evaluate(
        predictions,
        truth,
        0.5,
    )

    return {
        "mode": mode,
        "inference_calls": expected_calls,
        "median_seconds": round(
            statistics.median(durations), 6
        ),
        "minimum_seconds": round(min(durations), 6),
        "maximum_seconds": round(max(durations), 6),
        "detections": len(predictions),
        "metrics": metrics,
        "predictions": expected_predictions,
    }


def benchmark(repeats=3):

    if not 1 <= repeats <= 10:
        raise ValueError("Repeats must be between 1 and 10")

    image, truth = create_fixture()

    with image:

        results = {
            mode: run_case(
                mode,
                image,
                truth,
                repeats,
            )
            for mode in (
                "baseline",
                "tiled",
                "multiscale",
            )
        }

    return {
        "benchmark": "synthetic_small_object_detection",
        "python": platform.python_version(),
        "platform": platform.platform(),
        "image_dimensions": [1600, 1200],
        "ground_truth_count": len(truth),
        "minimum_resized_marker_pixels": 8,
        "repeats": repeats,
        "results": results,
        "limitations": (
            "Controlled colored-marker detector; "
            "not real YOLO accuracy or throughput."
        ),
    }


def main():

    parser = argparse.ArgumentParser(
        description=__doc__
    )

    parser.add_argument(
        "--repeats",
        type=int,
        default=3,
    )

    args = parser.parse_args()

    print(json.dumps(
        benchmark(args.repeats),
        indent=2,
        allow_nan=False,
    ))


if __name__ == "__main__":
    main()
