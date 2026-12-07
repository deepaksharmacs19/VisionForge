import csv
import json
import os
import subprocess
import sys
import tempfile
import unittest

from pathlib import Path
from unittest.mock import patch

from visionforge.schema import Detection
from visionforge.map_evaluation import evaluate_map
from visionforge.map_reports import (
    write_map_json,
    write_map_csv,
    validate_report_paths,
)


class MapReportingTest(unittest.TestCase):

    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)

        self.root = Path(temporary.name)

        self.predictions = self.root / "predictions.json"
        self.truth = self.root / "truth.json"

        self.json_out = self.root / "reports" / "metrics.json"
        self.csv_out = self.root / "reports" / "metrics.csv"

        self.targets = {
            "image_a.png": [
                Detection("person", 1.0, (0, 0, 100, 100)),
            ],
            "image_b.png": [
                Detection("car", 1.0, (0, 0, 100, 100)),
            ],
        }

        self.detected = {
            "image_a.png": [
                Detection("person", 0.95, (0, 0, 100, 100)),
            ],
            "image_b.png": [
                Detection("car", 0.9, (0, 0, 60, 100)),
            ],
        }

        for path, dataset in (
            (self.predictions, self.detected),
            (self.truth, self.targets),
        ):

            path.write_text(
                json.dumps({
                    image_id: [row.to_dict() for row in rows]
                    for image_id, rows in dataset.items()
                }),
                encoding="utf-8",
            )

        self.report = evaluate_map(
            self.detected,
            self.targets,
            include_curves=True,
        )

    def execute_cli(self, *arguments):

        return subprocess.run(
            [
                sys.executable,
                "-m", "visionforge",
                "eval-map",
                "--predictions", str(self.predictions),
                "--truth", str(self.truth),
                *arguments,
            ],
            capture_output=True,
            text=True,
            timeout=30,
        )

    def test_json_round_trip(self):
        write_map_json(self.report, self.json_out)

        self.assertEqual(
            json.loads(self.json_out.read_text(encoding="utf-8")),
            self.report,
        )

    def test_csv_row_count(self):
        write_map_csv(self.report, self.csv_out)

        with self.csv_out.open(encoding="utf-8", newline="") as stream:
            rows = list(csv.DictReader(stream))

        self.assertEqual(len(rows), 30)

        self.assertEqual(
            sum(row["scope"] == "dataset" for row in rows),
            10,
        )

    def test_csv_metric_values(self):
        write_map_csv(self.report, self.csv_out)

        with self.csv_out.open(encoding="utf-8", newline="") as stream:
            rows = list(csv.DictReader(stream))

        row = next(
            row for row in rows
            if row["label"] == "car"
            and float(row["iou_threshold"]) == 0.75
        )

        self.assertEqual(float(row["ap"]), 0.0)
        self.assertEqual(int(row["fp"]), 1)
        self.assertEqual(int(row["fn"]), 1)

    def test_atomic_json_failure_preserves_previous_report(self):

        write_map_json(self.report, self.json_out)

        original = self.json_out.read_bytes()

        with patch(
            "visionforge.map_reports.json.dump",
            side_effect=RuntimeError("Injected serialization failure"),
        ):

            with self.assertRaises(RuntimeError):
                write_map_json(self.report, self.json_out)

        self.assertEqual(self.json_out.read_bytes(), original)
        self.assertFalse(list(self.root.rglob("*.part")))

    def test_input_overwrite_rejected(self):
        with self.assertRaises(ValueError):
            validate_report_paths(
                (self.predictions, self.truth),
                (self.predictions,),
            )

    def test_duplicate_output_paths_rejected(self):
        with self.assertRaises(ValueError):
            validate_report_paths(
                (self.predictions, self.truth),
                (self.json_out, self.json_out),
            )

    def test_hard_link_destination_rejected(self):

        alias = self.root / "alias.json"

        try:
            os.link(self.truth, alias)
        except (OSError, NotImplementedError):
            self.skipTest("Hard links unavailable")

        with self.assertRaises(ValueError):
            validate_report_paths(
                (self.predictions, self.truth),
                (alias,),
            )

    def test_undefined_ap_serialization(self):

        report = evaluate_map(
            {"a": [Detection("unknown", 0.9, (0, 0, 5, 5))]},
            {"a": []},
        )

        write_map_json(report, self.json_out)

        loaded = json.loads(
            self.json_out.read_text(encoding="utf-8")
        )

        self.assertIsNone(loaded["map"])

    def test_cli_end_to_end(self):

        result = self.execute_cli(
            "--curves",
            "--json-out", str(self.json_out),
            "--csv-out", str(self.csv_out),
        )

        self.assertEqual(result.returncode, 0, result.stderr)

        report = json.loads(result.stdout)

        self.assertAlmostEqual(report["map_50"], 1.0)
        self.assertAlmostEqual(report["map_75"], 0.5)
        self.assertAlmostEqual(report["map_50_95"], 0.65)

        self.assertEqual(
            report,
            json.loads(self.json_out.read_text(encoding="utf-8")),
        )

        self.assertTrue(self.csv_out.is_file())
        self.assertFalse(list(self.root.rglob("*.part")))

    def test_cli_custom_thresholds(self):

        result = self.execute_cli(
            "--iou-thresholds", "0.5", "0.75",
        )

        self.assertEqual(result.returncode, 0, result.stderr)

        report = json.loads(result.stdout)

        self.assertEqual(report["iou_thresholds"], [0.5, 0.75])
        self.assertAlmostEqual(report["map"], 0.75)
        self.assertIsNone(report["map_50_95"])

    def test_cli_invalid_threshold(self):

        result = self.execute_cli(
            "--iou-thresholds", "1.5",
        )

        self.assertNotEqual(result.returncode, 0)
        self.assertIn("threshold", result.stderr.lower())

    def test_cli_protects_input_files(self):

        original = self.truth.read_bytes()

        result = self.execute_cli(
            "--json-out", str(self.truth),
        )

        self.assertNotEqual(result.returncode, 0)
        self.assertEqual(self.truth.read_bytes(), original)


if __name__ == "__main__":
    unittest.main()
