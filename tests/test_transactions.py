import json
import tempfile
import unittest

from pathlib import Path
from unittest.mock import patch

from PIL import Image

from visionforge.transactions import (
    TransactionError,
    publish_annotation,
    recover_annotation,
    _publish_file,
)


OLD = [{"label": "old"}]
NEW = [{"label": "new"}]


class SimulatedFailure(RuntimeError):
    pass


def interrupt_at(expected):
    def fault(phase):
        if phase == expected:
            raise SimulatedFailure(phase)
    return fault


class TransactionTest(unittest.TestCase):

    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)

        self.root = Path(temp.name)
        self.output = self.root / "result.png"
        self.sidecar = self.output.with_suffix(".json")

        self.transaction = (
            self.root / ".result.annotation-transaction"
        )

        self.lock = (
            self.root / ".result.annotation-lock"
        )

        self.image = Image.new("RGB", (64, 64), "red")

    def publish(self, metadata=NEW, fault=None):
        publish_annotation(
            self.output,
            self.image,
            metadata,
            fault=fault,
        )

    def interrupt(self, phase):
        with self.assertRaises(SimulatedFailure):
            self.publish(fault=interrupt_at(phase))

    def assert_clean(self):
        self.assertFalse(self.transaction.exists())
        self.assertFalse(self.lock.exists())

    def read_metadata(self):
        return json.loads(
            self.sidecar.read_text(encoding="utf-8")
        )

    def test_successful_publication(self):
        self.publish()

        self.assertTrue(self.output.is_file())
        self.assertEqual(self.read_metadata(), NEW)
        self.assert_clean()

    def test_jpeg_publication(self):
        output = self.root / "photo.jpg"

        publish_annotation(output, self.image, NEW)

        with Image.open(output) as image:
            self.assertEqual(image.format, "JPEG")

    def test_successful_existing_output_replacement(self):
        self.publish(OLD)
        self.publish(NEW)

        self.assertEqual(self.read_metadata(), NEW)
        self.assert_clean()

    def test_recovery_after_prepare(self):
        self.interrupt("after-prepare")

        self.assertFalse(self.output.exists())

        self.assertEqual(
            recover_annotation(self.output),
            "committed",
        )

        self.assertEqual(self.read_metadata(), NEW)
        self.assert_clean()

    def test_recovery_after_image_publication(self):
        self.interrupt("after-image-publication")

        self.assertTrue(self.output.exists())
        self.assertFalse(self.sidecar.exists())

        self.assertEqual(
            recover_annotation(self.output),
            "committed",
        )

        self.assertEqual(self.read_metadata(), NEW)
        self.assert_clean()

    def test_recovery_after_json_publication(self):
        self.interrupt("after-json-publication")

        self.assertEqual(self.read_metadata(), NEW)

        self.assertEqual(
            recover_annotation(self.output),
            "committed",
        )

        self.assert_clean()

    def test_recovery_after_commit(self):
        self.interrupt("after-commit")

        self.assertEqual(
            recover_annotation(self.output),
            "committed",
        )

        self.assertEqual(self.read_metadata(), NEW)
        self.assert_clean()

    def test_recovery_is_idempotent(self):
        self.interrupt("after-prepare")

        recover_annotation(self.output)

        for _ in range(5):
            self.assertEqual(
                recover_annotation(self.output),
                "nothing-to-recover",
            )

        self.assert_clean()

    def test_rollback_new_outputs(self):
        self.interrupt("after-image-publication")

        self.assertEqual(
            recover_annotation(self.output, rollback=True),
            "rolled-back",
        )

        self.assertFalse(self.output.exists())
        self.assertFalse(self.sidecar.exists())
        self.assert_clean()

    def test_rollback_restores_previous_pair(self):
        self.publish(OLD)

        original_image = self.output.read_bytes()
        original_json = self.sidecar.read_bytes()

        self.image = Image.new("RGB", (64, 64), "blue")

        self.interrupt("after-json-publication")

        recover_annotation(self.output, rollback=True)

        self.assertEqual(
            self.output.read_bytes(),
            original_image,
        )

        self.assertEqual(
            self.sidecar.read_bytes(),
            original_json,
        )

        self.assert_clean()

    def test_corrupted_staged_image_rejected(self):
        self.interrupt("after-prepare")

        (self.transaction / "image.new").write_bytes(
            b"corrupted"
        )

        with self.assertRaisesRegex(
            TransactionError, "Corrupted staged artifact"
        ):
            recover_annotation(self.output)

        self.assertFalse(self.output.exists())
        self.assertTrue(self.transaction.exists())

    def test_corrupted_staged_metadata_rejected(self):
        self.interrupt("after-prepare")

        (self.transaction / "metadata.new").write_bytes(
            b"corrupted"
        )

        with self.assertRaises(TransactionError):
            recover_annotation(self.output)

        self.assertFalse(self.output.exists())

    def test_corrupted_backup_rejected(self):
        self.publish(OLD)
        self.interrupt("after-json-publication")

        (self.transaction / "metadata.backup").write_bytes(
            b"corrupted"
        )

        with self.assertRaisesRegex(
            TransactionError, "Corrupted transaction backup"
        ):
            recover_annotation(self.output, rollback=True)

        self.assertEqual(self.read_metadata(), NEW)

    def test_missing_backup_rejected(self):
        self.publish(OLD)
        self.interrupt("after-json-publication")

        (self.transaction / "image.backup").unlink()

        with self.assertRaisesRegex(
            TransactionError, "Missing transaction backup"
        ):
            recover_annotation(self.output, rollback=True)

        self.assertEqual(self.read_metadata(), NEW)

    def test_invalid_journal_rejected(self):
        self.interrupt("after-prepare")

        (self.transaction / "journal.json").write_text(
            "{invalid",
            encoding="utf-8",
        )

        with self.assertRaises(TransactionError):
            recover_annotation(self.output)

        self.assertTrue(self.transaction.exists())

    def test_unknown_journal_version_rejected(self):
        self.interrupt("after-prepare")

        journal = self.transaction / "journal.json"

        state = json.loads(
            journal.read_text(encoding="utf-8")
        )

        state["version"] = 999

        journal.write_text(
            json.dumps(state),
            encoding="utf-8",
        )

        with self.assertRaisesRegex(
            TransactionError, "Unsupported journal version"
        ):
            recover_annotation(self.output)

    def test_unknown_directory_entry_preserved(self):
        self.interrupt("after-prepare")

        unrelated = self.transaction / "important.txt"
        unrelated.write_text("preserve me")

        with self.assertRaisesRegex(
            TransactionError, "Unexpected transaction entry"
        ):
            recover_annotation(self.output)

        self.assertEqual(
            unrelated.read_text(),
            "preserve me",
        )

    def test_second_writer_rejected(self):
        self.interrupt("after-prepare")

        with self.assertRaisesRegex(
            TransactionError, "requires recovery"
        ):
            self.publish()

        recover_annotation(self.output)
        self.assert_clean()

    def test_active_writer_lock_rejected(self):
        self.lock.mkdir()

        with self.assertRaisesRegex(
            TransactionError, "writer is active"
        ):
            self.publish()

        self.assertTrue(self.lock.exists())

    def test_committed_transaction_cannot_rollback(self):
        self.interrupt("after-commit")

        with self.assertRaisesRegex(
            TransactionError, "cannot be rolled back"
        ):
            recover_annotation(self.output, rollback=True)

        recover_annotation(self.output)
        self.assert_clean()

    def test_committed_artifact_corruption_detected(self):
        self.interrupt("after-commit")

        self.sidecar.write_text("corrupted")

        with self.assertRaisesRegex(
            TransactionError, "integrity check failed"
        ):
            recover_annotation(self.output)

    def test_interrupted_rollback_resumes(self):
        self.publish(OLD)

        old_image = self.output.read_bytes()
        old_metadata = self.sidecar.read_bytes()

        self.image = Image.new("RGB", (64, 64), "blue")
        self.interrupt("after-json-publication")

        def fail_metadata_restore(source, destination):
            if source.name == "metadata.backup":
                raise SimulatedFailure("Rollback interrupted")

            return _publish_file(source, destination)

        with patch(
            "visionforge.transactions._publish_file",
            side_effect=fail_metadata_restore,
        ):
            with self.assertRaises(SimulatedFailure):
                recover_annotation(self.output, rollback=True)

        self.assertEqual(
            recover_annotation(self.output),
            "rolled-back",
        )

        self.assertEqual(self.output.read_bytes(), old_image)
        self.assertEqual(self.sidecar.read_bytes(), old_metadata)
        self.assert_clean()

    def test_unprepared_transaction_cleanup(self):
        self.transaction.mkdir()
        (self.transaction / "image.new").write_bytes(b"incomplete")

        self.assertEqual(
            recover_annotation(self.output),
            "cleanup-completed",
        )

        self.assert_clean()

    def test_unsupported_output_format(self):
        with self.assertRaises(ValueError):
            publish_annotation(
                self.root / "result.bmp",
                self.image,
                NEW,
            )


if __name__ == "__main__":
    unittest.main()
