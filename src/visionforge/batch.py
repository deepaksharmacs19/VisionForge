"""Batch annotation with bounded parallel execution."""

import json
from pathlib import Path

from PIL import UnidentifiedImageError

from .processing import Detector, process_image
from .parallel import (
    WorkerLocalDetector,
    bounded_parallel_map,
    validate_parallel_options,
)


IMAGE_SUFFIXES = {
    ".png", ".jpg", ".jpeg", ".webp", ".bmp"
}


def discover_images(directory: Path) -> list[Path]:
    if not directory.is_dir():
        raise NotADirectoryError(directory)

    images = sorted(
        (
            path for path in directory.iterdir()
            if path.is_file()
            and path.suffix.lower() in IMAGE_SUFFIXES
        ),
        key=lambda path: path.name.lower(),
    )

    if not images:
        raise ValueError(
            f"no supported images in {directory}"
        )

    stems = [path.stem.lower() for path in images]

    if len(set(stems)) != len(stems):
        raise ValueError(
            "input images have duplicate stems; "
            "rename them before batch processing"
        )

    return images


def process_batch(
    input_dir: Path,
    output_dir: Path,
    *,
    detections_dir: Path | None = None,
    detector: Detector | None = None,
    detector_factory=None,
    confidence: float = 0.5,
    nms: float = 0.4,
    size: int = 416,
    workers: int = 1,
    max_in_flight: int | None = None,
) -> dict:

    max_in_flight = validate_parallel_options(
        workers, max_in_flight
    )

    sources = sum(
        source is not None
        for source in (
            detections_dir,
            detector,
            detector_factory,
        )
    )

    if sources != 1:
        raise ValueError(
            "Choose exactly one detection source: "
            "detections_dir, detector or detector_factory"
        )

    if workers > 1 and detector is not None:
        raise ValueError(
            "Parallel inference requires a detector factory; "
            "shared detector instances are not supported"
        )

    if input_dir.resolve() == output_dir.resolve():
        raise ValueError(
            "input and output directories must differ"
        )

    images = discover_images(input_dir)

    if any(
        image.stem.lower() == "manifest"
        for image in images
    ):
        raise ValueError(
            "Image stem 'manifest' is reserved "
            "for the batch report"
        )

    if (
        detections_dir is not None
        and detections_dir.resolve() == output_dir.resolve()
    ):
        raise ValueError(
            "Prediction and output directories must differ"
        )

    worker_detectors = (
        WorkerLocalDetector(detector_factory)
        if detector_factory is not None
        else None
    )

    output_dir.mkdir(parents=True, exist_ok=True)

    def process_one(image):
        target = output_dir / (image.stem + ".png")

        predictions_path = (
            detections_dir / (image.stem + ".json")
            if detections_dir is not None
            else None
        )

        try:
            active_detector = (
                worker_detectors.get()
                if worker_detectors is not None
                else detector
            )

            predictions = process_image(
                image,
                target,
                detections_path=predictions_path,
                detector=active_detector,
                confidence=confidence,
                nms=nms,
                size=size,
            )

            return {
                "image": image.name,
                "status": "ok",
                "detections": len(predictions),
                "output": target.name,
            }

        except (
            OSError,
            ValueError,
            KeyError,
            TypeError,
            RuntimeError,
            UnidentifiedImageError,
        ) as exc:
            return {
                "image": image.name,
                "status": "error",
                "error": str(exc),
            }

    entries = bounded_parallel_map(
        process_one,
        images,
        workers=workers,
        max_in_flight=max_in_flight,
    )

    result = {
        "processed": len(images),
        "succeeded": sum(
            row["status"] == "ok"
            for row in entries
        ),
        "failed": sum(
            row["status"] == "error"
            for row in entries
        ),
        "images": entries,
    }

    (output_dir / "manifest.json").write_text(
        json.dumps(result, indent=2) + "\n",
        encoding="utf-8",
    )

    return result
