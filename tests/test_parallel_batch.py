import json
import tempfile
import threading
import unittest

from pathlib import Path
from unittest.mock import patch

from PIL import Image

from visionforge.batch import process_batch
from visionforge.cli import parser, run
from visionforge.schema import Detection


class ParallelBatchTest(unittest.TestCase):

    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)

        self.root = Path(temp.name)
        self.images = self.root / "images"
        self.predictions = self.root / "predictions"

        self.images.mkdir()
        self.predictions.mkdir()

        self.metadata = [{
            "label": "person",
            "confidence": 0.9,
            "box": [10, 10, 30, 30],
        }]

        for index in range(32):
            name = f"image_{index:03d}"

            Image.new(
                "RGB", (100, 100), "white"
            ).save(self.images / f"{name}.png")

            (self.predictions / f"{name}.json").write_text(
                json.dumps(self.metadata),
                encoding="utf-8",
            )

    def test_sequential_parallel_equivalence(self):
        first = self.root / "sequential"
        second = self.root / "parallel"

        sequential = process_batch(
            self.images,
            first,
            detections_dir=self.predictions,
        )

        parallel = process_batch(
            self.images,
            second,
            detections_dir=self.predictions,
            workers=4,
            max_in_flight=8,
        )

        self.assertEqual(sequential, parallel)
        self.assertEqual(parallel["succeeded"], 32)

        for artifact in first.iterdir():
            self.assertEqual(
                artifact.read_bytes(),
                (second / artifact.name).read_bytes(),
            )

    def test_missing_predictions_isolated(self):
        (self.predictions / "image_005.json").unlink()

        report = process_batch(
            self.images,
            self.root / "output",
            detections_dir=self.predictions,
            workers=4,
        )

        self.assertEqual(report["processed"], 32)
        self.assertEqual(report["succeeded"], 31)
        self.assertEqual(report["failed"], 1)

        errors = [
            row for row in report["images"]
            if row["status"] == "error"
        ]

        self.assertEqual(
            errors[0]["image"],
            "image_005.png",
        )

    def test_corrupted_image_isolated(self):
        (self.images / "image_010.png").write_bytes(
            b"invalid image"
        )

        report = process_batch(
            self.images,
            self.root / "output",
            detections_dir=self.predictions,
            workers=4,
        )

        self.assertEqual(report["succeeded"], 31)
        self.assertEqual(report["failed"], 1)

    def test_manifest_ordering(self):
        report = process_batch(
            self.images,
            self.root / "output",
            detections_dir=self.predictions,
            workers=4,
        )

        names = [
            row["image"]
            for row in report["images"]
        ]

        self.assertEqual(names, sorted(names))

    def test_worker_local_inference(self):
        instances = []
        lock = threading.Lock()
        barrier = threading.Barrier(4)

        class Detector:
            def __init__(self):
                self.owner = threading.get_ident()
                self.calls = 0

                with lock:
                    instances.append(self)

            def detect(
                self, image,
                confidence=.5, nms=.4, size=416,
            ):
                if self.owner != threading.get_ident():
                    raise RuntimeError("Shared detector")

                self.calls += 1

                if self.calls == 1:
                    barrier.wait(timeout=10)

                return [
                    Detection(
                        "person",
                        .9,
                        (10, 10, 30, 30),
                    )
                ]

        report = process_batch(
            self.images,
            self.root / "output",
            detector_factory=Detector,
            workers=4,
            max_in_flight=8,
        )

        self.assertEqual(report["succeeded"], 32)
        self.assertEqual(len(instances), 4)

        self.assertEqual(
            sum(instance.calls for instance in instances),
            32,
        )

    def test_shared_detector_rejected(self):
        with self.assertRaisesRegex(
            ValueError, "shared detector"
        ):
            process_batch(
                self.images,
                self.root / "output",
                detector=object(),
                workers=4,
            )

    def test_conflicting_sources_rejected(self):
        with self.assertRaises(ValueError):
            process_batch(
                self.images,
                self.root / "output",
                detections_dir=self.predictions,
                detector=object(),
                workers=2,
            )

    def test_prediction_directory_collision(self):
        with self.assertRaisesRegex(
            ValueError,
            "Prediction and output directories",
        ):
            process_batch(
                self.images,
                self.predictions,
                detections_dir=self.predictions,
                workers=4,
            )

    def test_manifest_collision_rejected(self):
        Image.new("RGB", (100, 100)).save(
            self.images / "manifest.png"
        )

        with self.assertRaisesRegex(
            ValueError, "reserved"
        ):
            process_batch(
                self.images,
                self.root / "output",
                detections_dir=self.predictions,
                workers=4,
            )

    def test_cli_parallel_options(self):
        args = parser().parse_args([
            "batch",
            str(self.images),
            "--output-dir", str(self.root / "output"),
            "--detections-dir", str(self.predictions),
            "--workers", "4",
            "--max-in-flight", "8",
        ])

        self.assertEqual(args.workers, 4)
        self.assertEqual(args.max_in_flight, 8)

    def test_cli_configuration_forwarding(self):
        args = parser().parse_args([
            "batch",
            str(self.images),
            "--output-dir", str(self.root / "output"),
            "--detections-dir", str(self.predictions),
            "--workers", "4",
            "--max-in-flight", "8",
        ])

        with patch(
            "visionforge.cli.process_batch",
            return_value={"failed": 0},
        ) as batch:
            self.assertEqual(run(args), 0)

        options = batch.call_args.kwargs

        self.assertEqual(options["workers"], 4)
        self.assertEqual(options["max_in_flight"], 8)

    def test_default_cli_worker_count(self):
        args = parser().parse_args([
            "batch",
            str(self.images),
            "--output-dir", str(self.root / "output"),
        ])

        self.assertEqual(args.workers, 1)
        self.assertIsNone(args.max_in_flight)


if __name__ == "__main__":
    unittest.main()
