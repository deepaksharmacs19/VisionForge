import json
import tempfile
import unittest

from pathlib import Path
from unittest.mock import Mock, patch

from PIL import Image

from visionforge.resumable import process_resumable_batch
from visionforge.checkpoints import CheckpointStore
from visionforge.cli import parser


class ResumableBatchTest(unittest.TestCase):

    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)

        self.root = Path(temp.name)
        self.images = self.root / "images"
        self.predictions = self.root / "predictions"
        self.output = self.root / "output"

        self.images.mkdir()
        self.predictions.mkdir()

        for index in range(10):
            self.create_image(index)

    def create_image(self, index, color="white"):
        name = f"image_{index:03d}"

        Image.new(
            "RGB", (100, 100), color
        ).save(self.images / f"{name}.png")

        (self.predictions / f"{name}.json").write_text(
            json.dumps([{
                "label": "person",
                "confidence": 0.95,
                "box": [10, 10, 30, 30],
            }]),
            encoding="utf-8",
        )

    def execute(self, **kwargs):
        return process_resumable_batch(
            self.images,
            self.output,
            detections_dir=self.predictions,
            **kwargs,
        )

    def test_initial_execution(self):
        report = self.execute()

        self.assertEqual(report["newly_processed"], 10)
        self.assertEqual(report["failed"], 0)
        self.assertEqual(report["skipped"], 0)

    def test_unchanged_batch_skipped(self):
        self.execute()

        with patch(
            "visionforge.resumable.process_image"
        ) as process:
            report = self.execute()

        process.assert_not_called()
        self.assertEqual(report["skipped"], 10)

    def test_modified_image_reprocessed(self):
        self.execute()
        self.create_image(3, "blue")

        report = self.execute()

        self.assertEqual(report["newly_processed"], 1)
        self.assertEqual(report["skipped"], 9)

    def test_modified_predictions_reprocessed(self):
        self.execute()

        (self.predictions / "image_002.json").write_text("[]")

        report = self.execute()

        self.assertEqual(report["newly_processed"], 1)
        self.assertEqual(report["skipped"], 9)

    def test_corrupted_output_reprocessed(self):
        self.execute()

        (self.output / "image_004.json").write_text("invalid")

        report = self.execute()

        self.assertEqual(report["newly_processed"], 1)
        self.assertEqual(report["skipped"], 9)

    def test_missing_output_reprocessed(self):
        self.execute()

        (self.output / "image_003.png").unlink()

        report = self.execute()

        self.assertEqual(report["newly_processed"], 1)
        self.assertEqual(report["skipped"], 9)

    def test_configuration_change_reprocesses_all(self):
        self.execute(confidence=0.5)

        report = self.execute(confidence=0.8)

        self.assertEqual(report["newly_processed"], 10)
        self.assertEqual(report["skipped"], 0)

    def test_source_revision_change_reprocesses_all(self):
        with patch(
            "visionforge.resumable.pipeline_fingerprint",
            return_value="revision-one",
        ):
            self.execute()

        with patch(
            "visionforge.resumable.pipeline_fingerprint",
            return_value="revision-two",
        ):
            report = self.execute()

        self.assertEqual(report["newly_processed"], 10)

    def test_force_reprocessing(self):
        self.execute()

        report = self.execute(force=True)

        self.assertEqual(report["newly_processed"], 10)
        self.assertEqual(report["skipped"], 0)

    def test_failed_image_retry(self):
        prediction = self.predictions / "image_001.json"
        prediction.write_text("invalid JSON")

        first = self.execute()

        self.assertEqual(first["failed"], 1)

        prediction.write_text("[]")

        second = self.execute()

        self.assertEqual(second["failed"], 0)
        self.assertEqual(second["newly_processed"], 1)
        self.assertEqual(second["skipped"], 9)

    def test_manifest_matches_final_report(self):
        report = self.execute()

        manifest = json.loads(
            (self.output / "manifest.json").read_text()
        )

        self.assertEqual(manifest, report)
        self.assertEqual(manifest["pending"], 0)

    def test_detector_factory_not_called_on_resume(self):
        detector = Mock()
        detector.detect.return_value = []

        factory = Mock(return_value=detector)

        options = {
            "detector_factory": factory,
            "model_identity": "model-one",
        }

        first = process_resumable_batch(
            self.images, self.output, **options
        )

        self.assertEqual(first["newly_processed"], 10)

        factory.reset_mock()

        second = process_resumable_batch(
            self.images, self.output, **options
        )

        factory.assert_not_called()
        self.assertEqual(second["skipped"], 10)

    def test_model_identity_invalidation(self):
        detector = Mock()
        detector.detect.return_value = []

        for identity in ("model-one", "model-two"):
            report = process_resumable_batch(
                self.images,
                self.output,
                detector_factory=lambda: detector,
                model_identity=identity,
            )

            self.assertEqual(report["newly_processed"], 10)

    def test_large_workflow(self):
        for index in range(10, 100):
            self.create_image(index)

        first = self.execute()
        self.assertEqual(first["newly_processed"], 100)

        second = self.execute()
        self.assertEqual(second["skipped"], 100)

        self.create_image(10, "blue")
        (self.output / "image_020.json").write_text("corrupted")
        (self.output / "image_030.png").unlink()

        third = self.execute()

        self.assertEqual(third["newly_processed"], 3)
        self.assertEqual(third["skipped"], 97)
        self.assertEqual(third["failed"], 0)

        with CheckpointStore(
            self.output / ".batch-checkpoints.sqlite3"
        ) as store:
            self.assertEqual(
                store.summary()["completed"], 100
            )

    def test_cli_resume_options(self):
        args = parser().parse_args([
            "batch",
            str(self.images),
            "--output-dir", str(self.output),
            "--resume",
            "--force-reprocess",
        ])

        self.assertTrue(args.resume)
        self.assertTrue(args.force_reprocess)


if __name__ == "__main__":
    unittest.main()
