"""Reproducible offline batch annotation performance benchmark."""

import argparse
import hashlib
import json
import platform
import statistics
import tempfile
import time

from pathlib import Path

from PIL import Image

from visionforge.batch import process_batch


def create_dataset(root, count, width, height):
    images = root / "images"
    predictions = root / "predictions"

    images.mkdir()
    predictions.mkdir()

    metadata = [
        {
            "label": "object",
            "confidence": 0.95,
            "box": [
                width // 4,
                height // 4,
                width // 2,
                height // 2,
            ],
        }
    ]

    for index in range(count):
        name = f"image_{index:05d}"

        color = (
            index * 17 % 256,
            index * 31 % 256,
            index * 47 % 256,
        )

        Image.new(
            "RGB",
            (width, height),
            color,
        ).save(images / f"{name}.png")

        (predictions / f"{name}.json").write_text(
            json.dumps(metadata),
            encoding="utf-8",
        )

    return images, predictions


def artifact_fingerprints(directory):
    fingerprints = {}

    for path in sorted(directory.iterdir()):
        if not path.is_file():
            continue

        digest = hashlib.sha256()

        with path.open("rb") as stream:
            while chunk := stream.read(1024 * 1024):
                digest.update(chunk)

        fingerprints[path.name] = digest.hexdigest()

    return fingerprints


def benchmark(
    count=100,
    width=640,
    height=480,
    worker_counts=(1, 2, 4, 8),
    repeats=3,
):
    if not 1 <= count <= 1000:
        raise ValueError("Image count must be between 1 and 1000")

    if not 32 <= width <= 4096:
        raise ValueError("Width must be between 32 and 4096")

    if not 32 <= height <= 4096:
        raise ValueError("Height must be between 32 and 4096")

    if not 1 <= repeats <= 10:
        raise ValueError("Repeats must be between 1 and 10")

    if not worker_counts or worker_counts[0] != 1:
        raise ValueError("First worker count must be 1")

    if any(not 1 <= value <= 16 for value in worker_counts):
        raise ValueError("Workers must be between 1 and 16")

    if len(set(worker_counts)) != len(worker_counts):
        raise ValueError("Duplicate worker counts")

    results = []
    reference = None
    baseline = None

    with tempfile.TemporaryDirectory(
        prefix="visionforge-benchmark-"
    ) as directory:

        root = Path(directory)

        images, predictions = create_dataset(
            root,
            count,
            width,
            height,
        )

        for workers in worker_counts:
            durations = []

            for repeat in range(repeats):
                with tempfile.TemporaryDirectory(
                    dir=root,
                    prefix="run-",
                ) as run_directory:

                    output = Path(run_directory)

                    start = time.perf_counter()

                    report = process_batch(
                        images,
                        output,
                        detections_dir=predictions,
                        workers=workers,
                        max_in_flight=workers * 2,
                    )

                    elapsed = time.perf_counter() - start

                    if report["succeeded"] != count:
                        raise RuntimeError(
                            "Benchmark encountered failed annotations"
                        )

                    fingerprints = artifact_fingerprints(
                        output
                    )

                    if reference is None:
                        reference = fingerprints

                    elif fingerprints != reference:
                        raise RuntimeError(
                            "Output artifacts differ from baseline"
                        )

                    durations.append(elapsed)

            median = statistics.median(durations)

            if baseline is None:
                baseline = median

            results.append({
                "workers": workers,
                "max_in_flight": workers * 2,
                "median_seconds": round(median, 6),
                "minimum_seconds": round(min(durations), 6),
                "maximum_seconds": round(max(durations), 6),
                "images_per_second": round(count / median, 2),
                "speedup": round(baseline / median, 3),
                "parallel_efficiency": round(
                    baseline / median / workers,
                    3,
                ),
                "artifact_equivalence": True,
            })

    return {
        "benchmark": "offline_annotation",
        "python": platform.python_version(),
        "platform": platform.platform(),
        "processor": platform.processor(),
        "image_count": count,
        "image_width": width,
        "image_height": height,
        "repeats": repeats,
        "results": results,
    }


def main():
    parser = argparse.ArgumentParser(
        description=__doc__
    )

    parser.add_argument(
        "--images", type=int, default=100
    )
    parser.add_argument(
        "--width", type=int, default=640
    )
    parser.add_argument(
        "--height", type=int, default=480
    )
    parser.add_argument(
        "--workers",
        type=int,
        nargs="+",
        default=[1, 2, 4, 8],
    )
    parser.add_argument(
        "--repeats", type=int, default=3
    )
    parser.add_argument(
        "--json-out", type=Path
    )

    args = parser.parse_args()

    report = benchmark(
        count=args.images,
        width=args.width,
        height=args.height,
        worker_counts=tuple(args.workers),
        repeats=args.repeats,
    )

    rendered = json.dumps(report, indent=2)

    print(rendered)

    if args.json_out:
        args.json_out.parent.mkdir(
            parents=True,
            exist_ok=True,
        )
        args.json_out.write_text(
            rendered + "\n",
            encoding="utf-8",
        )


if __name__ == "__main__":
    main()
