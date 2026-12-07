import tempfile
import unittest

from pathlib import Path
from unittest.mock import patch
from importlib.metadata import PackageNotFoundError

from visionforge.checkpoints import (
    CheckpointStore,
    CheckpointError,
    file_fingerprint,
    configuration_fingerprint,
    exclusive_batch_session,
)

from visionforge.resumable import (
    package_version,
    pipeline_fingerprint,
)


class CheckpointTest(unittest.TestCase):

    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)

        self.root = Path(temp.name)
        self.database = self.root / "checkpoints.sqlite3"
        self.output = self.root / "result.png"

        self.output.write_bytes(b"image artifact")
        self.output.with_suffix(".json").write_text("[]")

    def complete(self, store):
        store.mark_processing("image.png", "input", "config")
        store.mark_completed("image.png", self.output, 0)

    def test_persistence_after_database_reopen(self):
        with CheckpointStore(self.database) as store:
            self.complete(store)

        with CheckpointStore(self.database) as store:
            self.assertEqual(
                store.get("image.png")["status"],
                "completed",
            )
            self.assertTrue(
                store.can_resume(
                    "image.png", "input", "config", self.output
                )
            )

    def test_input_fingerprint_invalidation(self):
        with CheckpointStore(self.database) as store:
            self.complete(store)

            self.assertFalse(
                store.can_resume(
                    "image.png", "modified", "config", self.output
                )
            )

    def test_configuration_invalidation(self):
        with CheckpointStore(self.database) as store:
            self.complete(store)

            self.assertFalse(
                store.can_resume(
                    "image.png", "input", "modified", self.output
                )
            )

    def test_corrupted_image_invalidation(self):
        with CheckpointStore(self.database) as store:
            self.complete(store)
            self.output.write_bytes(b"corrupted")

            self.assertFalse(
                store.can_resume(
                    "image.png", "input", "config", self.output
                )
            )

    def test_corrupted_sidecar_invalidation(self):
        with CheckpointStore(self.database) as store:
            self.complete(store)
            self.output.with_suffix(".json").write_text("invalid")

            self.assertFalse(
                store.can_resume(
                    "image.png", "input", "config", self.output
                )
            )

    def test_missing_artifact_invalidation(self):
        with CheckpointStore(self.database) as store:
            self.complete(store)
            self.output.unlink()

            self.assertFalse(
                store.can_resume(
                    "image.png", "input", "config", self.output
                )
            )

    def test_interrupted_task_not_reusable(self):
        with CheckpointStore(self.database) as store:
            store.mark_processing("image.png", "input", "config")

            self.assertFalse(
                store.can_resume(
                    "image.png", "input", "config", self.output
                )
            )

    def test_failed_task_retry(self):
        with CheckpointStore(self.database) as store:
            store.mark_processing("image.png", "input", "config")
            store.mark_failed("image.png", "Temporary error")

            self.assertEqual(
                store.get("image.png")["status"], "failed"
            )

            self.complete(store)

            self.assertEqual(
                store.get("image.png")["attempts"], 2
            )

    def test_invalid_completion_transition(self):
        with CheckpointStore(self.database) as store:
            with self.assertRaises(CheckpointError):
                store.mark_completed(
                    "unknown.png", self.output, 0
                )

    def test_invalid_detection_count(self):
        with CheckpointStore(self.database) as store:
            store.mark_processing("image.png", "input", "config")

            with self.assertRaises(ValueError):
                store.mark_completed(
                    "image.png", self.output, -1
                )

    def test_checkpoint_summary(self):
        with CheckpointStore(self.database) as store:
            self.complete(store)

            store.mark_processing("pending.png", "a", "b")
            store.mark_processing("failed.png", "a", "b")
            store.mark_failed("failed.png", "Error")

            self.assertEqual(store.summary(), {
                "processing": 1,
                "completed": 1,
                "failed": 1,
                "total": 3,
            })

    def test_configuration_hash_order_independence(self):
        self.assertEqual(
            configuration_fingerprint({"a": 1, "b": 2}),
            configuration_fingerprint({"b": 2, "a": 1}),
        )

    def test_same_size_content_change_detected(self):
        path = self.root / "sample.bin"

        path.write_bytes(b"AAAA")
        before = file_fingerprint(path)

        path.write_bytes(b"BBBB")

        self.assertNotEqual(
            before, file_fingerprint(path)
        )

    def test_source_revision_invalidation(self):
        source = self.root / "module.py"

        source.write_text("VALUE = 1")
        before = pipeline_fingerprint(self.root)

        source.write_text("VALUE = 2")

        self.assertNotEqual(
            before, pipeline_fingerprint(self.root)
        )

    def test_missing_package_metadata_fallback(self):
        with patch(
            "visionforge.resumable.version",
            side_effect=PackageNotFoundError("visionforge"),
        ):
            self.assertEqual(
                package_version("visionforge"),
                "source-development",
            )

    def test_concurrent_session_rejected(self):
        with exclusive_batch_session(self.root):
            with self.assertRaises(CheckpointError):
                with exclusive_batch_session(self.root):
                    pass

        self.assertFalse(
            (self.root / ".batch-session.lock").exists()
        )

    def test_session_lock_released_after_exception(self):
        with self.assertRaises(RuntimeError):
            with exclusive_batch_session(self.root):
                raise RuntimeError("Interrupted")

        self.assertFalse(
            (self.root / ".batch-session.lock").exists()
        )

    def test_unsupported_schema_rejected(self):
        with CheckpointStore(self.database) as store:
            store.connection.execute(
                "PRAGMA user_version=999"
            )

        with self.assertRaises(CheckpointError):
            CheckpointStore(self.database)


if __name__ == "__main__":
    unittest.main()
