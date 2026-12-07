"""Recoverable publication of annotated images and JSON sidecars."""

import hashlib
import json
import os
import shutil
from contextlib import contextmanager
from pathlib import Path

from PIL import Image


class TransactionError(RuntimeError):
    """Annotation transaction could not be completed safely."""


def _sync_file(path):
    with path.open("rb+") as stream:
        stream.flush()
        os.fsync(stream.fileno())


def _sync_directory(path):
    if os.name != "nt":
        fd = os.open(path, os.O_RDONLY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)


def _digest(path):
    digest = hashlib.sha256()

    with path.open("rb") as stream:
        while chunk := stream.read(1024 * 1024):
            digest.update(chunk)

    return digest.hexdigest()


def _transaction_path(output):
    return output.parent / (
        "." + output.stem + ".annotation-transaction"
    )


def _lock_path(output):
    return output.parent / (
        "." + output.stem + ".annotation-lock"
    )


@contextmanager
def _exclusive_writer(output):
    lock = _lock_path(output)

    try:
        lock.mkdir()
    except FileExistsError as exc:
        raise TransactionError(
            "Annotation writer is active or a stale lock exists"
        ) from exc

    try:
        yield
    finally:
        lock.rmdir()


def _write_journal(directory, state):
    temporary = directory / "journal.tmp"
    journal = directory / "journal.json"

    with temporary.open("w", encoding="utf-8") as stream:
        json.dump(state, stream, indent=2)
        stream.flush()
        os.fsync(stream.fileno())

    os.replace(temporary, journal)
    _sync_directory(directory)


def _publish_file(source, destination):
    temporary = source.with_name(
        source.name + ".publish"
    )

    shutil.copyfile(source, temporary)
    _sync_file(temporary)

    os.replace(temporary, destination)
    _sync_directory(destination.parent)


def _validate_output_path(output):
    if output.suffix.lower() not in {
        ".png", ".jpg", ".jpeg"
    }:
        raise ValueError("Unsupported annotation image format")

    for destination in (
        output, output.with_suffix(".json")
    ):
        if destination.is_symlink():
            raise TransactionError(
                "Symbolic-link outputs are not supported"
            )

        if destination.exists() and not destination.is_file():
            raise TransactionError(
                "Output must be a regular file"
            )

    return output


def _validate_transaction_directory(directory):
    allowed = {
        "journal.json",
        "journal.tmp",
        "image.new",
        "metadata.new",
        "image.backup",
        "metadata.backup",
        "image.new.publish",
        "metadata.new.publish",
        "image.backup.publish",
        "metadata.backup.publish",
    }

    if directory.is_symlink() or not directory.is_dir():
        raise TransactionError(
            "Invalid transaction directory"
        )

    for child in directory.iterdir():
        if (
            child.name not in allowed
            or child.is_symlink()
            or not child.is_file()
        ):
            raise TransactionError(
                f"Unexpected transaction entry: {child.name}"
            )


def _validate_journal(state, output):
    if not isinstance(state, dict):
        raise TransactionError("Invalid transaction journal")

    if state.get("version") != 1:
        raise TransactionError("Unsupported journal version")

    if state.get("image") != output.name:
        raise TransactionError("Transaction image mismatch")

    if state.get("sidecar") != output.with_suffix(".json").name:
        raise TransactionError("Transaction sidecar mismatch")

    if state.get("phase") not in {
        "prepared", "committed", "rolling-back", "rolled-back"
    }:
        raise TransactionError("Invalid transaction phase")

    for key in ("image_sha256", "json_sha256"):
        value = state.get(key)

        if (
            not isinstance(value, str)
            or len(value) != 64
            or any(c not in "0123456789abcdef" for c in value)
        ):
            raise TransactionError("Invalid journal checksum")

    for key in ("had_image", "had_json"):
        if type(state.get(key)) is not bool:
            raise TransactionError("Invalid backup state")


def _load_journal(directory, output):
    try:
        state = json.loads(
            (directory / "journal.json").read_text(
                encoding="utf-8"
            )
        )
    except (OSError, ValueError) as exc:
        raise TransactionError(
            "Unable to read transaction journal"
        ) from exc

    _validate_journal(state, output)
    return state


def _verify_staged_files(directory, state):
    image = directory / "image.new"
    sidecar = directory / "metadata.new"

    for path, expected in (
        (image, state["image_sha256"]),
        (sidecar, state["json_sha256"]),
    ):
        if not path.is_file():
            raise TransactionError(
                f"Missing staged artifact: {path.name}"
            )

        if _digest(path) != expected:
            raise TransactionError(
                f"Corrupted staged artifact: {path.name}"
            )


def _restore_backup(directory, destination, name, existed):
    if existed:
        source = directory / name

        if not source.is_file():
            raise TransactionError(
                f"Missing transaction backup: {name}"
            )

        _publish_file(source, destination)
    else:
        destination.unlink(missing_ok=True)
        _sync_directory(destination.parent)


def _rollback(directory, output, state):
    if state["phase"] == "rolled-back":
        return

    # Validate both backups before modifying either output.
    for key, name in (
        ("had_image", "image.backup"),
        ("had_json", "metadata.backup"),
    ):
        if state[key]:
            backup = directory / name

            if not backup.is_file():
                raise TransactionError(
                    f"Missing transaction backup: {name}"
                )

            checksum_key = (
                "backup_image_sha256"
                if key == "had_image"
                else "backup_json_sha256"
            )

            if _digest(backup) != state.get(checksum_key):
                raise TransactionError(
                    f"Corrupted transaction backup: {name}"
                )

    state["phase"] = "rolling-back"
    _write_journal(directory, state)

    _restore_backup(
        directory,
        output,
        "image.backup",
        state["had_image"],
    )

    _restore_backup(
        directory,
        output.with_suffix(".json"),
        "metadata.backup",
        state["had_json"],
    )

    state["phase"] = "rolled-back"
    _write_journal(directory, state)


def _finish(directory, output, state, fault=None):
    if state["phase"] in {"rolling-back", "rolled-back"}:
        raise TransactionError(
            "Rollback has already started"
        )

    _verify_staged_files(directory, state)

    _publish_file(directory / "image.new", output)

    if fault:
        fault("after-image-publication")

    _publish_file(
        directory / "metadata.new",
        output.with_suffix(".json"),
    )

    if fault:
        fault("after-json-publication")

    state["phase"] = "committed"
    _write_journal(directory, state)

    if fault:
        fault("after-commit")


def _cleanup(directory):
    _validate_transaction_directory(directory)
    # Preserve the journal until finalization is known.
    for child in directory.iterdir():
        if child.name != "journal.json":
            if not child.is_file():
                raise TransactionError(
                    "Unexpected transaction directory entry"
                )
            child.unlink()

    (directory / "journal.json").unlink(missing_ok=True)
    directory.rmdir()
    _sync_directory(directory.parent)


def publish_annotation(output, image, metadata, *, fault=None):
    output = _validate_output_path(Path(output))
    output.parent.mkdir(parents=True, exist_ok=True)

    sidecar = output.with_suffix(".json")
    directory = _transaction_path(output)

    with _exclusive_writer(output):

        if directory.exists():
            raise TransactionError(
                "Pending annotation transaction requires recovery"
            )

        directory.mkdir()

        try:
            image_stage = directory / "image.new"
            json_stage = directory / "metadata.new"

            image_format = (
                "PNG"
                if output.suffix.lower() == ".png"
                else "JPEG"
            )

            image.save(image_stage, format=image_format)

            json_stage.write_text(
                json.dumps(metadata, indent=2) + "\n",
                encoding="utf-8",
            )

            _sync_file(image_stage)
            _sync_file(json_stage)

            state = {
                "version": 1,
                "phase": "prepared",
                "image": output.name,
                "sidecar": sidecar.name,
                "had_image": output.exists(),
                "had_json": sidecar.exists(),
                "image_sha256": _digest(image_stage),
                "json_sha256": _digest(json_stage),
            }

            for source, name in (
                (output, "image.backup"),
                (sidecar, "metadata.backup"),
            ):
                if source.exists():
                    backup = directory / name
                    shutil.copyfile(source, backup)
                    _sync_file(backup)

                    checksum_key = (
                        "backup_image_sha256"
                        if name == "image.backup"
                        else "backup_json_sha256"
                    )

                    state[checksum_key] = _digest(backup)

            _write_journal(directory, state)
            _sync_directory(directory.parent)

        except Exception:
            # No output publication has started.
            shutil.rmtree(directory)
            raise

        if fault:
            fault("after-prepare")

        # Preserve recovery data if publication fails.
        _finish(directory, output, state, fault)
        _cleanup(directory)


def recover_annotation(output, *, rollback=False):
    output = _validate_output_path(Path(output))

    directory = _transaction_path(output)

    if directory.is_symlink():
        raise TransactionError(
            "Invalid transaction directory"
        )

    if not directory.exists():
        return "nothing-to-recover"

    with _exclusive_writer(output):

        if not directory.exists():
            return "nothing-to-recover"

        _validate_transaction_directory(directory)

        if not (directory / "journal.json").exists():
            # No prepared transaction was persisted, or cleanup
            # was interrupted after successful finalization.
            _cleanup(directory)
            return "cleanup-completed"

        state = _load_journal(directory, output)

        if state["phase"] == "committed":
            if rollback:
                raise TransactionError(
                    "Committed transaction cannot be rolled back"
                )

            if (
                not output.is_file()
                or not output.with_suffix(".json").is_file()
                or _digest(output) != state["image_sha256"]
                or _digest(output.with_suffix(".json"))
                   != state["json_sha256"]
            ):
                raise TransactionError(
                    "Committed output integrity check failed"
                )

            _cleanup(directory)
            return "committed"

        if rollback or state["phase"] in {
            "rolling-back", "rolled-back"
        }:
            _rollback(directory, output, state)
            _cleanup(directory)
            return "rolled-back"

        _finish(directory, output, state)
        _cleanup(directory)

        return "committed"
