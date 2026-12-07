import contextlib
import io
import json
import tempfile
import unittest

from pathlib import Path

from PIL import Image

from visionforge.cli import main
from visionforge.batch import process_batch
from visionforge.processing import process_image
from visionforge.transactions import publish_annotation


class TransactionIntegrationTest(unittest.TestCase):

    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)

        self.root = Path(temp.name)
        self.image = self.root / "input.png"
        self.predictions = self.root / "predictions.json"
        self.output = self.root / "result.png"

        Image.new("RGB", (100, 100), "white").save(
            self.image
        )

        self.metadata = [
            {
                "label": "person",
                "confidence": 0.9,
                "box": [10, 10, 40, 40],
            }
        ]

        self.predictions.write_text(
            json.dumps(self.metadata),
            encoding="utf-8",
        )

    def test_offline_annotation_transaction(self):
        result = process_image(
            self.image,
            self.output,
            detections_path=self.predictions,
        )

        self.assertEqual(len(result), 1)
        self.assertTrue(self.output.is_file())

        self.assertEqual(
            json.loads(
                self.output.with_suffix(".json").read_text()
            ),
            self.metadata,
        )

        self.assertFalse(
            (self.root / ".result.annotation-transaction").exists()
        )

    def test_input_image_overwrite_rejected(self):
        original = self.image.read_bytes()

        with self.assertRaises(ValueError):
            process_image(
                self.image,
                self.image,
                detections_path=self.predictions,
            )

        self.assertEqual(
            self.image.read_bytes(),
            original,
        )

    def test_prediction_sidecar_collision_rejected(self):
        original = self.predictions.read_bytes()

        with self.assertRaises(ValueError):
            process_image(
                self.image,
                self.root / "predictions.png",
                detections_path=self.predictions,
            )

        self.assertEqual(
            self.predictions.read_bytes(),
            original,
        )

    def test_truth_sidecar_collision_rejected(self):
        truth = self.root / "result.json"

        truth.write_text(
            json.dumps(self.metadata),
            encoding="utf-8",
        )

        original = truth.read_bytes()

        with contextlib.redirect_stderr(io.StringIO()):
            result = main([
                "check-image",
                str(self.image),
                "--detections", str(self.predictions),
                "--truth", str(truth),
                "--output", str(self.output),
            ])

        self.assertEqual(result, 1)
        self.assertEqual(truth.read_bytes(), original)
        self.assertFalse(self.output.exists())

    def test_batch_manifest_collision_rejected(self):
        inputs = self.root / "inputs"
        inputs.mkdir()

        Image.new("RGB", (100, 100)).save(
            inputs / "manifest.png"
        )

        with self.assertRaisesRegex(
            ValueError, "reserved"
        ):
            process_batch(
                inputs,
                self.root / "outputs",
                detections_dir=self.root,
            )

    def test_recovery_cli_without_pending_transaction(self):
        stdout = io.StringIO()

        with contextlib.redirect_stdout(stdout):
            result = main([
                "recover",
                str(self.output),
            ])

        self.assertEqual(result, 0)

        self.assertEqual(
            json.loads(stdout.getvalue())["status"],
            "nothing-to-recover",
        )

    def test_recovery_cli_completes_transaction(self):
        def interrupt(phase):
            if phase == "after-image-publication":
                raise RuntimeError("Interrupted")

        with self.assertRaises(RuntimeError):
            publish_annotation(
                self.output,
                Image.new("RGB", (64, 64)),
                self.metadata,
                fault=interrupt,
            )

        stdout = io.StringIO()

        with contextlib.redirect_stdout(stdout):
            result = main([
                "recover",
                str(self.output),
            ])

        self.assertEqual(result, 0)

        self.assertEqual(
            json.loads(stdout.getvalue())["status"],
            "committed",
        )

        self.assertTrue(
            self.output.with_suffix(".json").exists()
        )

    def test_recovery_cli_rolls_back_transaction(self):
        def interrupt(phase):
            if phase == "after-image-publication":
                raise RuntimeError("Interrupted")

        with self.assertRaises(RuntimeError):
            publish_annotation(
                self.output,
                Image.new("RGB", (64, 64)),
                self.metadata,
                fault=interrupt,
            )

        stdout = io.StringIO()

        with contextlib.redirect_stdout(stdout):
            result = main([
                "recover",
                str(self.output),
                "--rollback",
            ])

        self.assertEqual(result, 0)

        self.assertEqual(
            json.loads(stdout.getvalue())["status"],
            "rolled-back",
        )

        self.assertFalse(self.output.exists())

        self.assertFalse(
            self.output.with_suffix(".json").exists()
        )


if __name__ == "__main__":
    unittest.main()
