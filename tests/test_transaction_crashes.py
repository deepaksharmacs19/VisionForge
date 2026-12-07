import json
import subprocess
import sys
import tempfile
import unittest

from pathlib import Path

from PIL import Image

from visionforge.transactions import (
    TransactionError,
    publish_annotation,
    recover_annotation,
)


CRASH_PROGRAM = """
import os
import sys
from pathlib import Path
from PIL import Image
from visionforge.transactions import publish_annotation

def crash(phase):
    if phase == sys.argv[2]:
        os._exit(73)

publish_annotation(
    Path(sys.argv[1]),
    Image.new("RGB", (64, 64), "blue"),
    [{"label": "new"}],
    fault=crash,
)
"""


class ProcessCrashTest(unittest.TestCase):

    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)

        self.root = Path(temp.name)
        self.output = self.root / "result.png"
        self.sidecar = self.output.with_suffix(".json")
        self.lock = self.root / ".result.annotation-lock"

    def crash_worker(self, phase):
        result = subprocess.run(
            [
                sys.executable,
                "-c",
                CRASH_PROGRAM,
                str(self.output),
                phase,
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

        self.assertTrue(self.lock.exists())

        with self.assertRaisesRegex(
            TransactionError, "stale lock"
        ):
            recover_annotation(self.output)

        # The crashed subprocess has exited and been reaped.
        # Removing its abandoned lock is now safe.
        self.lock.rmdir()

    def assert_recovered(self):
        with Image.open(self.output) as image:
            self.assertEqual(
                image.getpixel((0, 0)),
                (0, 0, 255),
            )

        self.assertEqual(
            json.loads(
                self.sidecar.read_text(encoding="utf-8")
            ),
            [{"label": "new"}],
        )

        self.assertEqual(len(list(self.root.iterdir())), 2)

    def test_process_crash_after_prepare(self):
        self.crash_worker("after-prepare")

        self.assertFalse(self.output.exists())

        recover_annotation(self.output)
        self.assert_recovered()

    def test_process_crash_after_image_publication(self):
        self.crash_worker("after-image-publication")

        self.assertTrue(self.output.exists())
        self.assertFalse(self.sidecar.exists())

        recover_annotation(self.output)
        self.assert_recovered()

    def test_process_crash_after_json_publication(self):
        self.crash_worker("after-json-publication")

        recover_annotation(self.output)
        self.assert_recovered()

    def test_process_crash_after_commit(self):
        self.crash_worker("after-commit")

        recover_annotation(self.output)
        self.assert_recovered()

    def test_process_crash_rollback_existing_outputs(self):
        publish_annotation(
            self.output,
            Image.new("RGB", (64, 64), "red"),
            [{"label": "old"}],
        )

        old_image = self.output.read_bytes()
        old_json = self.sidecar.read_bytes()

        self.crash_worker("after-image-publication")

        self.assertEqual(
            recover_annotation(self.output, rollback=True),
            "rolled-back",
        )

        self.assertEqual(self.output.read_bytes(), old_image)
        self.assertEqual(self.sidecar.read_bytes(), old_json)

        self.assertEqual(len(list(self.root.iterdir())), 2)


if __name__ == "__main__":
    unittest.main()
