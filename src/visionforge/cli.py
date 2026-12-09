"""CLI: annotate a photo, score labeled predictions, or download optional weights."""

import argparse
import json
import sys
from pathlib import Path

from PIL import UnidentifiedImageError

from .batch import process_batch
from .dataset import evaluate_dataset, load_dataset
from .evaluation import evaluate
from .model_files import download_model
from .processing import process_image
from .reports import write_csv, write_json
from .schema import load_detections
from .tiled_detector import (
    TiledDetector,
    TiledInferenceOptions,
)
from .validation import validate_annotations


def add_tiled_arguments(command):
    group = command.add_argument_group("Tiled inference")

    group.add_argument(
        "--tiled", action="store_true",
        help="Enable overlapping tiled inference",
    )

    group.add_argument(
        "--tile-width", type=int,
        help="Tile width in pixels (default: 640)",
    )

    group.add_argument(
        "--tile-height", type=int,
        help="Tile height in pixels (default: 640)",
    )

    group.add_argument(
        "--tile-overlap", type=float,
        help="Fractional overlap (default: 0.25)",
    )

    group.add_argument(
        "--inference-sizes", type=int, nargs="+",
        help="Multiple network input resolutions",
    )

    group.add_argument(
        "--include-full-image",
        action="store_true",
        default=None,
        help="Include an additional full-image inference pass",
    )

    group.add_argument(
        "--fusion-method",
        choices=("nms", "wbf"),
        help="Global detection fusion strategy (default: nms)",
    )

    group.add_argument(
        "--fusion-iou", type=float,
        help="Global fusion IoU threshold (default: 0.55)",
    )

    group.add_argument(
        "--max-tiles", type=int,
    )

    group.add_argument(
        "--max-inference-calls", type=int,
    )

    group.add_argument(
        "--max-network-pixels", type=int,
    )

    group.add_argument(
        "--max-candidates", type=int,
    )

    group.add_argument(
        "--max-region-pixels", type=int,
        help="Maximum pixels in an individual source region",
    )


def tiled_options(args):

    arguments = {
        "tile_width": args.tile_width,
        "tile_height": args.tile_height,
        "overlap": args.tile_overlap,
        "inference_sizes": args.inference_sizes,
        "include_full_image": args.include_full_image,
        "fusion_method": args.fusion_method,
        "fusion_threshold": args.fusion_iou,
        "max_tiles": args.max_tiles,
        "max_calls": args.max_inference_calls,
        "max_network_pixels": args.max_network_pixels,
        "max_candidates": args.max_candidates,
        "max_region_pixels": args.max_region_pixels,
    }

    configured = {
        key: value
        for key, value in arguments.items()
        if value is not None
    }

    if not args.tiled:

        if configured:
            raise ValueError(
                "Tiled inference options require --tiled"
            )

        return None

    if (
        getattr(args, "detections", None) is not None
        or getattr(args, "detections_dir", None) is not None
    ):
        raise ValueError(
            "--tiled requires model inference, not offline detections"
        )

    return TiledInferenceOptions(**configured)


def parser() -> argparse.ArgumentParser:
    root = argparse.ArgumentParser(prog="visionforge", description="Annotate images and evaluate object detections")
    sub = root.add_subparsers(dest="command", required=True)
    a = sub.add_parser("annotate", help="Annotate one image; provide detections or a YOLOv3 model")
    a.add_argument("image", type=Path)
    a.add_argument("--output", type=Path, required=True, help="Annotated PNG/JPEG output path")
    a.add_argument("--detections", type=Path, help="JSON predictions; runs offline without YOLO")
    a.add_argument("--model-dir", type=Path, default=Path("models"))
    a.add_argument("--confidence", type=float, default=0.5)
    a.add_argument("--nms", type=float, default=0.4)
    a.add_argument("--size", type=int, default=416)
    e = sub.add_parser("eval", help="Compare detection JSON with labeled truth JSON")
    e.add_argument("--predictions", type=Path, required=True)
    e.add_argument("--truth", type=Path, required=True)
    e.add_argument("--iou", type=float, default=0.5)
    batch = sub.add_parser("batch", help="Process each image in a directory")
    batch.add_argument("input_dir", type=Path)
    batch.add_argument("--output-dir", type=Path, required=True)
    batch.add_argument("--detections-dir", type=Path, help="Per-image JSON named after each image stem; offline")
    batch.add_argument("--model-dir", type=Path, default=Path("models"))
    batch.add_argument("--confidence", type=float, default=.5)
    batch.add_argument("--nms", type=float, default=.4)
    batch.add_argument("--size", type=int, default=416)
    dataset = sub.add_parser("eval-dataset", help="Evaluate image-keyed prediction and truth JSON")
    dataset.add_argument("--predictions", type=Path, required=True)
    dataset.add_argument("--truth", type=Path, required=True)
    dataset.add_argument("--iou", type=float, default=.5)
    dataset.add_argument("--json-out", type=Path)
    dataset.add_argument("--csv-out", type=Path)
    validate = sub.add_parser("validate", help="Check annotation boxes against image bounds")
    validate.add_argument("image", type=Path)
    validate.add_argument("--detections", type=Path, required=True)
    check = sub.add_parser("check-image", help="Return passed true/false against expected labels or labeled boxes")
    check.add_argument("image", type=Path)
    expectation = check.add_mutually_exclusive_group(required=True)
    expectation.add_argument("--truth", type=Path, help="Manually labeled JSON boxes for IoU scoring")
    expectation.add_argument("--expect-label", action="append", help="Required object name; repeat for each label")
    check.add_argument("--detections", type=Path, help="Use saved predictions instead of running YOLO")
    check.add_argument("--model-dir", type=Path, default=Path("models"))
    check.add_argument("--output", type=Path, help="Annotated image (default: output/<name>_checked.png)")
    check.add_argument("--min-f1", type=float, default=.8, help="Required F1 for --truth (default: 0.8)")
    check.add_argument("--iou", type=float, default=.5)
    d = sub.add_parser("download-model", help="Download YOLOv3 files (large weights; online step)")
    d.add_argument("--model-dir", type=Path, default=Path("models"))
    for command in (a, batch, check):
        add_tiled_arguments(command)

    return root


def _detector(args: argparse.Namespace):
    from .detector import YoloDetector

    root = args.model_dir
    options = tiled_options(args)

    detector = YoloDetector(
        str(root / "yolov3.cfg"),
        str(root / "yolov3.weights"),
        str(root / "coco.names"),
    )

    if options is not None:
        return TiledDetector(detector, options)

    return detector


def run(args: argparse.Namespace) -> int:

    if args.command in ("annotate", "batch", "check-image"):
        tiled_options(args)
    if args.command == "download-model":
        download_model(args.model_dir)
        return 0
    if args.command == "eval":
        print(json.dumps(evaluate(load_detections(str(args.predictions)), load_detections(str(args.truth)), args.iou), indent=2))
        return 0
    if args.command == "eval-dataset":
        report = evaluate_dataset(load_dataset(args.predictions), load_dataset(args.truth), args.iou)
        if args.json_out:
            write_json(report, args.json_out)
        if args.csv_out:
            write_csv(report, args.csv_out)
        print(json.dumps(report, indent=2))
        return 0
    if args.command == "validate":
        report = validate_annotations(args.image, args.detections)
        print(json.dumps(report, indent=2))
        return 0 if report["valid"] else 1
    if args.command == "check-image":
        if not 0 <= args.min_f1 <= 1:
            raise ValueError("--min-f1 must be between 0 and 1")
        output = args.output or (Path("output") / (args.image.stem + "_checked.png"))
        predictions = process_image(args.image, output, detections_path=args.detections,
                                    detector=None if args.detections else _detector(args))
        if args.truth:
            truth = load_detections(str(args.truth))
            score = evaluate(predictions, truth, args.iou)
            passed = score["f1"] >= args.min_f1 or not predictions and not truth
            report = {"passed": passed, "mode": "boxes", "min_f1": args.min_f1, "score": score}
        else:
            expected = set(args.expect_label)
            missing = sorted(expected - {item.label for item in predictions})
            report = {"passed": not missing, "mode": "label-presence", "expected": sorted(expected),
                      "found": sorted({item.label for item in predictions}), "missing": missing}
        report["annotated_image"] = str(output)
        print(json.dumps(report, indent=2))
        return 0 if report["passed"] else 1
    if args.command == "batch":
        result = process_batch(args.input_dir, args.output_dir, detections_dir=args.detections_dir,
                               detector=None if args.detections_dir else _detector(args),
                               confidence=args.confidence, nms=args.nms, size=args.size)
        print(json.dumps(result, indent=2))
        return 0 if result["failed"] == 0 else 1
    detections = process_image(args.image, args.output, detections_path=args.detections,
                               detector=None if args.detections else _detector(args),
                               confidence=args.confidence, nms=args.nms, size=args.size)
    print(f"Saved {args.output} and {args.output.with_suffix('.json')} ({len(detections)} detections)")
    return 0


def main(argv: list[str] | None = None) -> int:
    args = parser().parse_args(argv)
    try:
        return run(args)
    except (OSError, ValueError, RuntimeError, KeyError, TypeError, UnidentifiedImageError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

