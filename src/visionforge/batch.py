"""Process a directory of images with one loaded model or per-image JSON."""

import json
from pathlib import Path

from PIL import UnidentifiedImageError

from .processing import Detector, process_image


IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".webp", ".bmp"}


def discover_images(directory: Path) -> list[Path]:
    if not directory.is_dir():
        raise NotADirectoryError(directory)
    images = sorted((p for p in directory.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES), key=lambda p: p.name.lower())
    if not images:
        raise ValueError(f"no supported images in {directory}")
    stems = [p.stem.lower() for p in images]
    if len(set(stems)) != len(stems):
        raise ValueError("input images have duplicate stems; rename them before batch processing")
    return images


def process_batch(input_dir: Path, output_dir: Path, *, detections_dir: Path | None = None,
                  detector: Detector | None = None, confidence: float = 0.5,
                  nms: float = 0.4, size: int = 416) -> dict:
    images = discover_images(input_dir)

    if any(image.stem.lower() == "manifest"
           for image in images):
        raise ValueError(
            "Image stem 'manifest' is reserved "
            "for the batch report"
        )
    if input_dir.resolve() == output_dir.resolve():
        raise ValueError("input and output directories must differ")
    if (detections_dir is None) == (detector is None):
        raise ValueError("choose detections_dir or detector")
    output_dir.mkdir(parents=True, exist_ok=True)
    entries = []
    for image in images:
        target = output_dir / (image.stem + ".png")
        predictions_path = detections_dir / (image.stem + ".json") if detections_dir else None
        try:
            predictions = process_image(image, target, detections_path=predictions_path,
                                        detector=detector, confidence=confidence, nms=nms, size=size)
            entries.append({"image": image.name, "status": "ok", "detections": len(predictions), "output": target.name})
        except (OSError, ValueError, KeyError, TypeError, RuntimeError, UnidentifiedImageError) as exc:
            entries.append({"image": image.name, "status": "error", "error": str(exc)})
    result = {"processed": len(images), "succeeded": sum(row["status"] == "ok" for row in entries),
              "failed": sum(row["status"] == "error" for row in entries), "images": entries}
    (output_dir / "manifest.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    return result

