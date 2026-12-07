"""Shared single-image pipeline for CLI and batch processing."""

from pathlib import Path
from typing import Protocol

from PIL import Image

from .render import annotate
from .schema import Detection, load_detections
from .transactions import publish_annotation


def _same_path(first: Path, second: Path) -> bool:
    if first.resolve() == second.resolve():
        return True

    try:
        return first.samefile(second)
    except FileNotFoundError:
        return False


def validate_output_paths(output, *inputs):
    destinations = (output, output.with_suffix(".json"))

    if _same_path(*destinations):
        raise ValueError("Image and JSON outputs must differ")

    for destination in destinations:
        for source in inputs:
            if source is not None and _same_path(
                destination, source
            ):
                raise ValueError(
                    "Output must differ from input files: "
                    f"{destination}"
                )


class Detector(Protocol):
    def detect(self, image: Image.Image, confidence: float = 0.5, nms: float = 0.4, size: int = 416) -> list[Detection]: ...


def process_image(image_path: Path, output: Path, *, detections_path: Path | None = None,
                  detector: Detector | None = None, confidence: float = 0.5,
                  nms: float = 0.4, size: int = 416) -> list[Detection]:
    if output.suffix.lower() not in {".png", ".jpg", ".jpeg"}:
        raise ValueError("output must end in .png, .jpg, or .jpeg")
    if detections_path is None and detector is None:
        raise ValueError("provide detections_path or detector")
    if detections_path is not None and detector is not None:
        raise ValueError("choose detections_path or detector")
    validate_output_paths(
        output, image_path, detections_path
    )
    with Image.open(image_path) as opened:
        opened.load()
        image = opened.convert("RGB")
    predictions = (load_detections(str(detections_path)) if detections_path is not None
                   else detector.detect(image, confidence, nms, size))
    rendered = annotate(image, predictions)
    publish_annotation(
        output,
        rendered,
        [item.to_dict() for item in predictions],
    )
    return predictions

