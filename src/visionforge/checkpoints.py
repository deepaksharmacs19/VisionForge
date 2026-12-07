"""Persistent checkpoints for resumable batch annotation."""

import hashlib
import json
import sqlite3

from contextlib import contextmanager
from pathlib import Path
from datetime import datetime, timezone


SCHEMA_VERSION = 1
CHUNK_SIZE = 1024 * 1024


class CheckpointError(RuntimeError):
    """Checkpoint storage or compatibility failure."""


def file_fingerprint(path):
    path = Path(path)
    digest = hashlib.sha256()

    with path.open("rb") as stream:
        while chunk := stream.read(CHUNK_SIZE):
            digest.update(chunk)

    return digest.hexdigest()


def configuration_fingerprint(configuration):
    encoded = json.dumps(
        configuration,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")

    return hashlib.sha256(encoded).hexdigest()


def input_fingerprint(image, predictions=None):
    return configuration_fingerprint({
        "image": file_fingerprint(image),
        "predictions": (
            file_fingerprint(predictions)
            if predictions is not None
            else None
        ),
    })


def utc_timestamp():
    return datetime.now(timezone.utc).isoformat()


def artifact_fingerprints(output):
    output = Path(output)

    return {
        "image": file_fingerprint(output),
        "metadata": file_fingerprint(
            output.with_suffix(".json")
        ),
    }


class CheckpointStore:

    def __init__(self, database):
        self.database = Path(database)

        self.database.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        self.connection = sqlite3.connect(
            self.database,
            timeout=10,
        )

        self.connection.row_factory = sqlite3.Row

        try:
            self.connection.execute(
                "PRAGMA journal_mode=WAL"
            )

            self.connection.execute(
                "PRAGMA synchronous=FULL"
            )

            self.connection.execute(
                "PRAGMA busy_timeout=10000"
            )

            self._initialize()

        except BaseException:
            self.connection.close()
            raise

    def _initialize(self):
        version = self.connection.execute(
            "PRAGMA user_version"
        ).fetchone()[0]

        if version not in (0, SCHEMA_VERSION):
            raise CheckpointError(
                f"Unsupported checkpoint schema: {version}"
            )

        with self.connection:
            self.connection.execute("""
                CREATE TABLE IF NOT EXISTS checkpoints (
                    image_key TEXT PRIMARY KEY,
                    input_hash TEXT NOT NULL,
                    config_hash TEXT NOT NULL,
                    status TEXT NOT NULL CHECK (
                        status IN (
                            'processing',
                            'completed',
                            'failed'
                        )
                    ),
                    image_hash TEXT,
                    metadata_hash TEXT,
                    detection_count INTEGER,
                    error TEXT,
                    attempts INTEGER NOT NULL DEFAULT 0,
                    updated_at TEXT NOT NULL
                )
            """)

            self.connection.execute(
                f"PRAGMA user_version={SCHEMA_VERSION}"
            )

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, traceback):
        self.close()

    def close(self):
        self.connection.close()

    def get(self, image_key):
        row = self.connection.execute(
            """
            SELECT *
            FROM checkpoints
            WHERE image_key = ?
            """,
            (image_key,),
        ).fetchone()

        return dict(row) if row is not None else None

    def can_resume(
        self,
        image_key,
        input_hash,
        config_hash,
        output,
    ):
        checkpoint = self.get(image_key)

        if checkpoint is None:
            return False

        if checkpoint["status"] != "completed":
            return False

        if checkpoint["input_hash"] != input_hash:
            return False

        if checkpoint["config_hash"] != config_hash:
            return False

        try:
            artifacts = artifact_fingerprints(output)

        except OSError:
            return False

        return (
            checkpoint["image_hash"]
            == artifacts["image"]

            and checkpoint["metadata_hash"]
            == artifacts["metadata"]
        )

    def mark_processing(
        self,
        image_key,
        input_hash,
        config_hash,
    ):
        with self.connection:
            self.connection.execute(
                """
                INSERT INTO checkpoints (
                    image_key,
                    input_hash,
                    config_hash,
                    status,
                    attempts,
                    updated_at
                )
                VALUES (?, ?, ?, 'processing', 1, ?)

                ON CONFLICT(image_key)
                DO UPDATE SET
                    input_hash = excluded.input_hash,
                    config_hash = excluded.config_hash,
                    status = 'processing',
                    attempts = checkpoints.attempts + 1,
                    image_hash = NULL,
                    metadata_hash = NULL,
                    detection_count = NULL,
                    error = NULL,
                    updated_at = excluded.updated_at
                """,
                (
                    image_key,
                    input_hash,
                    config_hash,
                    utc_timestamp(),
                ),
            )

    def mark_completed(
        self,
        image_key,
        output,
        detection_count,
    ):
        if (
            type(detection_count) is not int
            or detection_count < 0
        ):
            raise ValueError("Invalid detection count")

        artifacts = artifact_fingerprints(output)

        with self.connection:
            cursor = self.connection.execute(
                """
                UPDATE checkpoints
                SET
                    status = 'completed',
                    image_hash = ?,
                    metadata_hash = ?,
                    detection_count = ?,
                    error = NULL,
                    updated_at = ?
                WHERE image_key = ?
                AND status = 'processing'
                """,
                (
                    artifacts["image"],
                    artifacts["metadata"],
                    detection_count,
                    utc_timestamp(),
                    image_key,
                ),
            )

            if cursor.rowcount != 1:
                raise CheckpointError(
                    "Completion requires a processing checkpoint"
                )

    def mark_failed(self, image_key, error):
        with self.connection:
            cursor = self.connection.execute(
                """
                UPDATE checkpoints
                SET
                    status = 'failed',
                    image_hash = NULL,
                    metadata_hash = NULL,
                    detection_count = NULL,
                    error = ?,
                    updated_at = ?
                WHERE image_key = ?
                AND status = 'processing'
                """,
                (
                    str(error),
                    utc_timestamp(),
                    image_key,
                ),
            )

            if cursor.rowcount != 1:
                raise CheckpointError(
                    "Failure requires a processing checkpoint"
                )

    def summary(self):
        counts = {
            "processing": 0,
            "completed": 0,
            "failed": 0,
        }

        rows = self.connection.execute(
            """
            SELECT status, COUNT(*) AS total
            FROM checkpoints
            GROUP BY status
            """
        )

        for row in rows:
            counts[row["status"]] = row["total"]

        counts["total"] = sum(counts.values())

        return counts


@contextmanager
def exclusive_batch_session(output_dir):
    output_dir = Path(output_dir)

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    lock = output_dir / ".batch-session.lock"

    try:
        lock.mkdir()

    except FileExistsError as exc:
        raise CheckpointError(
            "Another resumable batch session is active "
            "or an abandoned lock exists"
        ) from exc

    try:
        yield

    finally:
        lock.rmdir()
