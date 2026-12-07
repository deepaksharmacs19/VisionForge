import json
import os
import subprocess
import sys
import tempfile
import unittest

from pathlib import Path

from PIL import Image

from visionforge.checkpoints import (
    CheckpointStore,
    CheckpointError,
)
from visionforge.resumable import process_resumable_batch


CRASH_PROGRAM = """
import os
import sys
from pathlib import Path
from visionforge import resumable

original = resumable.process_image
calls = 0

def crash_during_processing(image, output, **kwargs):
    global calls
    calls += 1

    if calls == 4:
        if sys.argv[4] == "partial":
            output.write_bytes(b"incomplete image")

        os._exit(73)

    return original(image, output, **kwargs)

resumable.process_image = crash_during_processing

resumable.process_resumable_batch(
    Path(sys.argv[1]),
    Path(sys.argv[2]),
    detections_dir=Path(sys.argv[3]),
)
"""


class ResumableCrashTest(unittest.TestCase):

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
            name = f"image_{index:03d}"

            Image.new(
                "RGB", (100, 100), "white"
            ).save(self.images / f"{name}.png")

            (self.predictions / f"{name}.json").write_text(
                json.dumps([{
                    "label": "person",
                    "confidence": 0.9,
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

    def crash_worker(self, mode="normal"):
        result = subprocess.run(
            [
                sys.executable,
                "-c",
                CRASH_PROGRAM,
                str(self.images),
                str(self.output),
                str(self.predictions),
                mode,
            ],
            capture_output=True,
            text=True,
            timeout=30,
        )

        self.assertEqual(
            result.returncode,
            73,
            msg=result.stderr,
        )

        lock = self.output / ".batch-session.lock"

        self.assertTrue(lock.exists())

        with self.assertRaises(CheckpointError):
            self.execute()

        # The crashed process has already terminated.
        lock.rmdir()

    def test_persistent_state_after_process_crash(self):
        self.crash_worker()

        with CheckpointStore(
            self.output / ".batch-checkpoints.sqlite3"
        ) as store:
            self.assertEqual(
                store.summary(),
                {
                    "processing": 1,
                    "completed": 3,
                    "failed": 0,
                    "total": 4,
                },
            )

    def test_resume_after_real_process_crash(self):
        self.crash_worker()

        report = self.execute()

        self.assertEqual(report["skipped"], 3)
        self.assertEqual(report["newly_processed"], 7)
        self.assertEqual(report["failed"], 0)
        self.assertEqual(report["pending"], 0)

    def test_partial_output_replaced_after_crash(self):
        self.crash_worker("partial")

        damaged = self.output / "image_003.png"

        self.assertEqual(
            damaged.read_bytes(),
            b"incomplete image",
        )

        report = self.execute()

        self.assertEqual(report["newly_processed"], 7)

        with Image.open(damaged) as image:
            image.verify()

        self.assertTrue(
            damaged.with_suffix(".json").exists()
        )

    def test_completed_artifacts_preserved_after_crash(self):
        self.crash_worker()

        before = {
            path.name: path.read_bytes()
            for path in self.output.glob("image_00[0-2].*")
        }

        self.assertEqual(len(before), 6)

        self.execute()

        for name, content in before.items():
            self.assertEqual(
                (self.output / name).read_bytes(),
                content,
            )

    def test_resume_uses_database_not_stale_manifest(self):
        self.crash_worker()

        manifest = json.loads(
            (self.output / "manifest.json").read_text()
        )

        self.assertEqual(manifest["processed"], 0)

        report = self.execute()

        self.assertEqual(report["skipped"], 3)
        self.assertEqual(report["succeeded"], 10)

    def test_repeated_resume_is_idempotent(self):
        self.crash_worker()
        self.execute()

        for _ in range(3):
            report = self.execute()

            self.assertEqual(report["skipped"], 10)
            self.assertEqual(report["newly_processed"], 0)

    def test_hard_link_collision_rejected(self):
        self.output.mkdir()

        source = self.images / "image_000.png"
        destination = self.output / "image_000.png"

        original = source.read_bytes()

        try:
            os.link(source, destination)
        except (OSError, NotImplementedError):
            self.skipTest("Hard links unsupported")

        with self.assertRaisesRegex(
            ValueError, "Hard-linked outputs"
        ):
            self.execute()

        self.assertEqual(source.read_bytes(), original)

    def test_directory_at_output_path_rejected(self):
        self.output.mkdir()

        (self.output / "image_000.png").mkdir()

        with self.assertRaisesRegex(
            ValueError, "regular file"
        ):
            self.execute()

    def test_prediction_directory_collision_rejected(self):
        with self.assertRaises(ValueError):
            process_resumable_batch(
                self.images,
                self.predictions,
                detections_dir=self.predictions,
            )


if __name__ == "__main__":
    unittest.main()
