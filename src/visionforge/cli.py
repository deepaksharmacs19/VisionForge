"""CLI: annotate a photo, score labeled predictions, or download optional weights."""

import argparse
import json
import sys
from pathlib import Path

from PIL import UnidentifiedImageError

from .batch import process_batch
from .dataset import evaluate_dataset, load_dataset
from .evaluation import evaluate
from .map_evaluation import (
    evaluate_map,
    DEFAULT_IOU_THRESHOLDS,
)
from .map_reports import (
    write_map_json,
    write_map_csv,
    validate_report_paths,
)
from .model_files import download_model
from .processing import process_image
from .reports import write_csv, write_json
from .schema import load_detections
from .validation import validate_annotations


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
    advanced = sub.add_parser(
        "eval-map",
        help="Evaluate multi-threshold average precision and mAP",
    )
    advanced.add_argument(
        "--predictions",
        type=Path,
        required=True,
    )
    advanced.add_argument(
        "--truth",
        type=Path,
        required=True,
    )
    advanced.add_argument(
        "--iou-thresholds",
        type=float,
        nargs="+",
        default=DEFAULT_IOU_THRESHOLDS,
        help="IoU thresholds (default: 0.50 through 0.95)",
    )
    advanced.add_argument(
        "--curves",
        action="store_true",
        help="Include precision-recall curves",
    )
    advanced.add_argument(
        "--json-out",
        type=Path,
    )
    advanced.add_argument(
        "--csv-out",
        type=Path,
    )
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
    return root


def _detector(args: argparse.Namespace):
    from .detector import YoloDetector

    root = args.model_dir
    return YoloDetector(str(root / "yolov3.cfg"), str(root / "yolov3.weights"), str(root / "coco.names"))


def run(args: argparse.Namespace) -> int:
    if args.command == "download-model":
        download_model(args.model_dir)
        return 0
    if args.command == "eval":
        print(json.dumps(evaluate(load_detections(str(args.predictions)), load_detections(str(args.truth)), args.iou), indent=2))
        return 0
    if args.command == "eval-map":

        validate_report_paths(
            (args.predictions, args.truth),
            (args.json_out, args.csv_out),
        )

        report = evaluate_map(
            load_dataset(args.predictions),
            load_dataset(args.truth),
            thresholds=args.iou_thresholds,
            include_curves=args.curves,
        )

        if args.json_out:
            write_map_json(report, args.json_out)

        if args.csv_out:
            write_map_csv(report, args.csv_out)

        print(json.dumps(
            report,
            indent=2,
            allow_nan=False,
        ))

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

