"""Structured reports for multi-threshold object detection metrics."""

import csv
import json
import os
import tempfile

from contextlib import contextmanager
from pathlib import Path


CSV_FIELDS = (
    "scope",
    "label",
    "iou_threshold",
    "ground_truth_count",
    "prediction_count",
    "ap",
    "tp",
    "fp",
    "fn",
    "precision",
    "recall",
    "f1",
)


@contextmanager
def atomic_report_file(path):
    path = Path(path)

    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    temporary = None

    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            newline="",
            dir=path.parent,
            prefix=".map-report-",
            suffix=".part",
            delete=False,
        ) as stream:

            temporary = Path(stream.name)

            yield stream

            stream.flush()
            os.fsync(stream.fileno())

        os.replace(temporary, path)

    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def write_map_json(report, path):
    with atomic_report_file(path) as stream:
        json.dump(
            report,
            stream,
            indent=2,
            ensure_ascii=False,
            allow_nan=False,
        )

        stream.write("\n")


def report_rows(report):
    """Yield dataset and class metrics in deterministic order."""

    ground_truth_count = sum(
        record["ground_truth_count"]
        for record in report["per_class"].values()
    )

    prediction_count = sum(
        record["prediction_count"]
        for record in report["per_class"].values()
    )

    for row in report["per_threshold"]:
        precision = row["micro_precision"]
        recall = row["micro_recall"]

        yield {
            "scope": "dataset",
            "label": "",
            "iou_threshold": row["iou_threshold"],
            "ground_truth_count": ground_truth_count,
            "prediction_count": prediction_count,
            "ap": row["map"],
            "tp": row["tp"],
            "fp": row["fp"],
            "fn": row["fn"],
            "precision": precision,
            "recall": recall,
            "f1": (
                2 * precision * recall / (precision + recall)
                if precision + recall else 0.0
            ),
        }

    for label, record in sorted(
        report["per_class"].items()
    ):
        for row in record["thresholds"]:
            yield {
                "scope": "class",
                "label": label,
                "iou_threshold": row["iou_threshold"],
                "ground_truth_count": record["ground_truth_count"],
                "prediction_count": record["prediction_count"],
                "ap": row["ap"],
                "tp": row["tp"],
                "fp": row["fp"],
                "fn": row["fn"],
                "precision": row["precision"],
                "recall": row["recall"],
                "f1": row["f1"],
            }


def write_map_csv(report, path):
    with atomic_report_file(path) as stream:

        writer = csv.DictWriter(
            stream,
            fieldnames=CSV_FIELDS,
        )

        writer.writeheader()
        writer.writerows(report_rows(report))


def validate_report_paths(inputs, outputs):
    """Prevent reports from overwriting input datasets."""

    protected = [Path(path) for path in inputs]
    destinations = []

    for output in outputs:

        if output is None:
            continue

        output = Path(output)

        if output.is_symlink():
            raise ValueError(
                "Symbolic-link report destinations are unsupported"
            )

        if output.exists():
            if not output.is_file():
                raise ValueError(
                    "Report destination must be a regular file"
                )

            if output.stat().st_nlink > 1:
                raise ValueError(
                    "Hard-linked report destinations are unsupported"
                )

        for other in protected + destinations:

            if output.resolve() == other.resolve():
                raise ValueError(
                    f"Conflicting report destination: {output}"
                )

            if output.exists() and other.exists():
                if output.samefile(other):
                    raise ValueError(
                        f"Report aliases another file: {output}"
                    )

        destinations.append(output)
