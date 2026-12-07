import hashlib
import io
import subprocess
import sys
import tempfile
import threading
import unittest

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest.mock import patch

from visionforge.cli import main
from visionforge.model_files import download_model


MODULE = "visionforge.model_files"
PAYLOAD = b"verified model artifact"
CHECKSUM = hashlib.sha256(PAYLOAD).hexdigest()
URL = "https://example.org/model"


class DownloadIntegrationTest(unittest.TestCase):

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)

    def test_cli_configuration_forwarded(self):
        with patch("visionforge.cli.download_model") as download:
            result = main([
                "download-model",
                "--model-dir", str(self.root),
                "--sha256", f"yolov3.weights={CHECKSUM}",
                "--timeout", "15",
                "--attempts", "4",
            ])

        self.assertEqual(result, 0)

        download.assert_called_once_with(
            self.root,
            checksums={"yolov3.weights": CHECKSUM},
            timeout=15.0,
            attempts=4,
        )

    def test_cli_rejects_malformed_checksum_argument(self):
        with patch("visionforge.cli.download_model") as download:
            result = main([
                "download-model",
                "--sha256", "invalid",
            ])

        self.assertEqual(result, 1)
        download.assert_not_called()

    def test_cli_rejects_duplicate_checksums(self):
        with patch("visionforge.cli.download_model") as download:
            result = main([
                "download-model",
                "--sha256", f"yolov3.weights={CHECKSUM}",
                "--sha256", f"yolov3.weights={CHECKSUM}",
            ])

        self.assertEqual(result, 1)
        download.assert_not_called()

    def test_unknown_artifact_rejected(self):
        with self.assertRaisesRegex(ValueError, "Unknown model"):
            download_model(
                self.root,
                checksums={"unknown.bin": CHECKSUM},
            )

        self.assertFalse(
            (self.root / ".download.lock").exists()
        )

    def test_concurrent_download_isolation(self):
        entered = threading.Event()
        release = threading.Event()

        def delayed_response(request, timeout):
            entered.set()

            if not release.wait(timeout=10):
                raise TimeoutError("Test synchronization failed")

            return io.BytesIO(PAYLOAD)

        with patch(
            MODULE + ".MODEL_FILES",
            {"model.bin": (URL,)}
        ):
            with patch(
                MODULE + ".urlopen",
                side_effect=delayed_response
            ) as opener:

                with ThreadPoolExecutor(max_workers=2) as pool:

                    first = pool.submit(
                        download_model,
                        self.root,
                        checksums={"model.bin": CHECKSUM},
                    )

                    try:
                        self.assertTrue(entered.wait(timeout=5))

                        self.assertTrue(
                            (self.root / ".download.lock").exists()
                        )

                        second = pool.submit(
                            download_model,
                            self.root,
                        )

                        with self.assertRaisesRegex(
                            RuntimeError, "download is active"
                        ):
                            second.result(timeout=5)

                    finally:
                        release.set()

                    first.result(timeout=10)

                self.assertEqual(opener.call_count, 1)

        self.assertEqual(
            (self.root / "model.bin").read_bytes(),
            PAYLOAD,
        )

        self.assertFalse(
            (self.root / ".download.lock").exists()
        )

        self.assertEqual(
            list(self.root.glob("*.part")),
            [],
        )

    def test_cross_process_lock_contention(self):
        entered = threading.Event()
        release = threading.Event()

        def delayed_response(request, timeout):
            entered.set()

            if not release.wait(timeout=30):
                raise TimeoutError("Test synchronization failed")

            return io.BytesIO(PAYLOAD)

        with patch(
            MODULE + ".MODEL_FILES",
            {"model.bin": (URL,)}
        ):
            with patch(
                MODULE + ".urlopen",
                side_effect=delayed_response
            ):
                with ThreadPoolExecutor(max_workers=1) as pool:
                    first = pool.submit(
                        download_model,
                        self.root,
                        checksums={"model.bin": CHECKSUM},
                    )

                    try:
                        self.assertTrue(entered.wait(timeout=5))

                        result = subprocess.run(
                            [
                                sys.executable,
                                "-m", "visionforge",
                                "download-model",
                                "--model-dir", str(self.root),
                            ],
                            capture_output=True,
                            text=True,
                            timeout=15,
                        )

                        self.assertEqual(result.returncode, 1)
                        self.assertIn(
                            "download is active",
                            result.stderr,
                        )

                    finally:
                        release.set()

                    first.result(timeout=10)

        self.assertFalse(
            (self.root / ".download.lock").exists()
        )


if __name__ == "__main__":
    unittest.main()
