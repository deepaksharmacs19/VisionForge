import hashlib
import io
import tempfile
import unittest

from pathlib import Path
from unittest.mock import patch
from urllib.error import HTTPError, URLError

from visionforge.model_files import (
    _download_with_fallback,
    download_model,
    sha256_file,
    verify_model_file,
    normalize_checksum,
    validate_download_options,
)


MODULE = "visionforge.model_files"
URL = "https://example.org/model"
PAYLOAD = b"valid model artifact"
CHECKSUM = hashlib.sha256(PAYLOAD).hexdigest()


class InterruptedStream(io.BytesIO):

    def __init__(self):
        super().__init__(PAYLOAD)
        self.calls = 0

    def read(self, size=-1):
        self.calls += 1

        if self.calls == 1:
            return super().read(4)

        raise ConnectionResetError("Interrupted connection")


class ResilientDownloadTest(unittest.TestCase):

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)

        self.root = Path(self.temp.name)
        self.target = self.root / "model.bin"

    def assert_no_partial_files(self):
        self.assertEqual(list(self.root.glob("*.part")), [])

    def test_streaming_sha256(self):
        self.target.write_bytes(PAYLOAD)
        self.assertEqual(sha256_file(self.target), CHECKSUM)

    def test_valid_cached_artifact(self):
        self.target.write_bytes(PAYLOAD)

        self.assertTrue(
            verify_model_file(
                self.target,
                len(PAYLOAD),
                CHECKSUM
            )
        )

    def test_same_size_corruption_detected(self):
        self.target.write_bytes(b"x" * len(PAYLOAD))

        self.assertFalse(
            verify_model_file(
                self.target,
                len(PAYLOAD),
                CHECKSUM
            )
        )

    def test_truncated_cache_detected(self):
        self.target.write_bytes(PAYLOAD[:4])

        self.assertFalse(
            verify_model_file(
                self.target,
                len(PAYLOAD)
            )
        )

    def test_empty_cached_file_rejected(self):
        self.target.touch()

        self.assertFalse(
            verify_model_file(self.target)
        )

    def test_successful_verified_download(self):
        with patch(
            MODULE + ".urlopen",
            return_value=io.BytesIO(PAYLOAD)
        ):
            _download_with_fallback(
                self.target,
                (URL,),
                len(PAYLOAD),
                expected_sha256=CHECKSUM,
            )

        self.assertEqual(self.target.read_bytes(), PAYLOAD)
        self.assert_no_partial_files()

    def test_checksum_mismatch_preserves_existing_file(self):
        original = b"previous model"
        self.target.write_bytes(original)

        with patch(
            MODULE + ".urlopen",
            return_value=io.BytesIO(b"x" * len(PAYLOAD))
        ):
            with self.assertRaisesRegex(
                RuntimeError, "checksum mismatch"
            ):
                _download_with_fallback(
                    self.target,
                    (URL,),
                    len(PAYLOAD),
                    expected_sha256=CHECKSUM,
                )

        self.assertEqual(self.target.read_bytes(), original)
        self.assert_no_partial_files()

    def test_interrupted_stream_is_retried(self):
        responses = [
            InterruptedStream(),
            io.BytesIO(PAYLOAD),
        ]

        with patch(
            MODULE + ".urlopen",
            side_effect=responses
        ) as opener:
            with patch(MODULE + ".time.sleep") as sleep:
                _download_with_fallback(
                    self.target,
                    (URL,),
                    len(PAYLOAD),
                    expected_sha256=CHECKSUM,
                    attempts=2,
                )

        self.assertEqual(opener.call_count, 2)
        sleep.assert_called_once_with(1)
        self.assertEqual(self.target.read_bytes(), PAYLOAD)
        self.assert_no_partial_files()

    def test_retry_budget_is_bounded(self):
        with patch(
            MODULE + ".urlopen",
            side_effect=URLError("Network unavailable")
        ) as opener:
            with patch(MODULE + ".time.sleep") as sleep:
                with self.assertRaises(RuntimeError):
                    _download_with_fallback(
                        self.target,
                        (URL,),
                        attempts=3,
                    )

        self.assertEqual(opener.call_count, 3)
        self.assertEqual(
            [call.args[0] for call in sleep.call_args_list],
            [1, 2]
        )

        self.assertFalse(self.target.exists())
        self.assert_no_partial_files()

    def test_http_503_is_retried(self):
        responses = [
            HTTPError(URL, 503, "Unavailable", {}, None),
            io.BytesIO(PAYLOAD),
        ]

        with patch(
            MODULE + ".urlopen",
            side_effect=responses
        ) as opener:
            with patch(MODULE + ".time.sleep"):
                _download_with_fallback(
                    self.target,
                    (URL,),
                    attempts=2,
                )

        self.assertEqual(opener.call_count, 2)
        self.assertEqual(self.target.read_bytes(), PAYLOAD)

    def test_http_403_switches_mirror_without_retry(self):
        backup = URL + "/backup"

        responses = [
            HTTPError(URL, 403, "Forbidden", {}, None),
            io.BytesIO(PAYLOAD),
        ]

        with patch(
            MODULE + ".urlopen",
            side_effect=responses
        ) as opener:
            with patch(MODULE + ".time.sleep") as sleep:
                used = _download_with_fallback(
                    self.target,
                    (URL, backup),
                )

        self.assertEqual(used, backup)
        self.assertEqual(opener.call_count, 2)
        sleep.assert_not_called()

    def test_oversized_download_rejected(self):
        with patch(
            MODULE + ".urlopen",
            return_value=io.BytesIO(b"x" * 100)
        ):
            with self.assertRaisesRegex(
                RuntimeError, "permitted limit"
            ):
                _download_with_fallback(
                    self.target,
                    (URL,),
                    max_bytes=10,
                )

        self.assertFalse(self.target.exists())
        self.assert_no_partial_files()

    def test_atomic_replace_failure_preserves_target(self):
        original = b"existing model"
        self.target.write_bytes(original)

        with patch(
            MODULE + ".urlopen",
            return_value=io.BytesIO(PAYLOAD)
        ):
            with patch(
                MODULE + ".os.replace",
                side_effect=PermissionError("Access denied")
            ):
                with self.assertRaises(PermissionError):
                    _download_with_fallback(
                        self.target,
                        (URL,),
                    )

        self.assertEqual(self.target.read_bytes(), original)
        self.assert_no_partial_files()

    def test_invalid_checksum_rejected(self):
        for checksum in ["abc", "z" * 64, 123, True]:
            with self.subTest(checksum=checksum):
                with self.assertRaises(ValueError):
                    normalize_checksum(checksum)

    def test_invalid_timeout_rejected(self):
        for timeout in [0, -1, 301, float("nan"), True]:
            with self.subTest(timeout=timeout):
                with self.assertRaises(ValueError):
                    validate_download_options(timeout, 3)

    def test_invalid_retry_count_rejected(self):
        for attempts in [0, -1, 11, 2.5, True]:
            with self.subTest(attempts=attempts):
                with self.assertRaises(ValueError):
                    validate_download_options(30, attempts)

    def test_existing_lock_blocks_download(self):
        lock = self.root / ".download.lock"
        lock.mkdir()

        with patch(MODULE + ".urlopen") as opener:
            with self.assertRaisesRegex(
                RuntimeError, "download is active"
            ):
                download_model(self.root)

        opener.assert_not_called()
        self.assertTrue(lock.exists())

    def test_lock_released_after_failure(self):
        with patch(
            MODULE + ".MODEL_FILES",
            {"model.bin": (URL,)}
        ):
            with patch(
                MODULE + ".urlopen",
                side_effect=URLError("Unavailable")
            ):
                with self.assertRaises(RuntimeError):
                    download_model(self.root, attempts=1)

        self.assertFalse(
            (self.root / ".download.lock").exists()
        )

    def test_corrupted_cache_is_replaced(self):
        self.target.write_bytes(b"invalid artifact")

        with patch(
            MODULE + ".MODEL_FILES",
            {"model.bin": (URL,)}
        ):
            with patch(
                MODULE + ".urlopen",
                return_value=io.BytesIO(PAYLOAD)
            ):
                download_model(
                    self.root,
                    checksums={"model.bin": CHECKSUM}
                )

        self.assertEqual(self.target.read_bytes(), PAYLOAD)
        self.assertFalse(
            (self.root / ".download.lock").exists()
        )
        self.assert_no_partial_files()

    def test_verified_cache_avoids_network(self):
        self.target.write_bytes(PAYLOAD)

        with patch(
            MODULE + ".MODEL_FILES",
            {"model.bin": (URL,)}
        ):
            with patch(MODULE + ".urlopen") as opener:
                download_model(
                    self.root,
                    checksums={"model.bin": CHECKSUM}
                )

        opener.assert_not_called()


if __name__ == "__main__":
    unittest.main()
