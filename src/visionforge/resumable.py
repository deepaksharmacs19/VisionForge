"""Resumable annotation using persistent SQLite checkpoints."""

import json
import os
import tempfile

from pathlib import Path
from importlib.metadata import version, PackageNotFoundError

from PIL import UnidentifiedImageError

from .batch import discover_images
from .processing import process_image
from .checkpoints import (
    CheckpointStore,
    CheckpointError,
    configuration_fingerprint,
    input_fingerprint,
    file_fingerprint,
    exclusive_batch_session,
)


MANIFEST_UPDATE_INTERVAL = 25


def pipeline_fingerprint(root=None):
    root = Path(root) if root is not None else Path(__file__).parent

    return configuration_fingerprint({
        path.relative_to(root).as_posix(): file_fingerprint(path)
        for path in sorted(root.rglob("*.py"))
    })


def package_version(name):
    try:
        return version(name)
    except PackageNotFoundError:
        return "source-development"


def write_manifest_atomic(path, report):
    temporary = None

    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=path.parent,
            prefix=".manifest-",
            suffix=".part",
            delete=False,
        ) as stream:

            temporary = Path(stream.name)

            json.dump(report, stream, indent=2)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())

        os.replace(temporary, path)

    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def build_report(total, entries):
    succeeded = sum(
        row["status"] == "ok"
        for row in entries
    )

    skipped = sum(
        row["status"] == "skipped"
        for row in entries
    )

    failed = sum(
        row["status"] == "error"
        for row in entries
    )

    return {
        "total": total,
        "processed": len(entries),
        "succeeded": succeeded + skipped,
        "newly_processed": succeeded,
        "skipped": skipped,
        "failed": failed,
        "pending": total - len(entries),
        "images": entries,
    }


def process_resumable_batch(
    input_dir,
    output_dir,
    *,
    detections_dir=None,
    detector_factory=None,
    model_identity=None,
    confidence=0.5,
    nms=0.4,
    size=416,
    force=False,
):
    input_dir = Path(input_dir)
    output_dir = Path(output_dir)

    if detections_dir is not None:
        detections_dir = Path(detections_dir)

    if (
        (detections_dir is None)
        == (detector_factory is None)
    ):
        raise ValueError(
            "Choose predictions or a detector factory"
        )

    if detector_factory is not None:
        if not callable(detector_factory):
            raise TypeError("Invalid detector factory")

        if not isinstance(model_identity, str) or not model_identity:
            raise ValueError(
                "Model identity is required for resumable inference"
            )

    if input_dir.resolve() == output_dir.resolve():
        raise ValueError(
            "Input and output directories must differ"
        )

    if (
        detections_dir is not None
        and detections_dir.resolve() == output_dir.resolve()
    ):
        raise ValueError(
            "Prediction and output directories must differ"
        )

    if not 0 < confidence <= 1 or not 0 <= nms <= 1:
        raise ValueError("Invalid inference thresholds")

    if type(size) is not int or size < 32 or size % 32:
        raise ValueError("Invalid inference size")

    images = discover_images(input_dir)

    if any(
        image.stem.lower() == "manifest"
        for image in images
    ):
        raise ValueError(
            "Image stem 'manifest' is reserved"
        )

    # Reject destinations that alias source files.
    protected = set()

    for image in images:
        protected.add(image.resolve())

        if detections_dir is not None:
            protected.add(
                (detections_dir / (image.stem + ".json")).resolve()
            )

    destinations = [
        output_dir / "manifest.json",
        output_dir / ".batch-checkpoints.sqlite3",
        output_dir / ".batch-checkpoints.sqlite3-wal",
        output_dir / ".batch-checkpoints.sqlite3-shm",
        output_dir / ".batch-checkpoints.sqlite3-journal",
    ]

    for image in images:
        target = output_dir / (image.stem + ".png")

        destinations.extend([
            target,
            target.with_suffix(".json"),
        ])

    seen = set()

    for destination in destinations:
        resolved = destination.resolve()

        if destination.is_symlink():
            raise ValueError("Symbolic-link outputs are unsupported")

        if destination.exists():
            if not destination.is_file():
                raise ValueError(
                    f"Output must be a regular file: {destination}"
                )

            if destination.stat().st_nlink > 1:
                raise ValueError(
                    f"Hard-linked outputs are unsupported: {destination}"
                )

        if resolved in protected or resolved in seen:
            raise ValueError(
                f"Conflicting output destination: {destination}"
            )

        seen.add(resolved)

    config_hash = configuration_fingerprint({
        "pipeline_version": 1,
        "source_fingerprint": pipeline_fingerprint(),
        "visionforge_version": package_version("visionforge"),
        "pillow_version": package_version("Pillow"),
        "source": (
            "offline"
            if detections_dir is not None
            else "model"
        ),
        "model_identity": model_identity,
        "confidence": confidence,
        "nms": nms,
        "size": size,
    })

    entries = []
    detector = None

    with exclusive_batch_session(output_dir):

        database = output_dir / ".batch-checkpoints.sqlite3"
        manifest = output_dir / "manifest.json"

        with CheckpointStore(database) as store:

            write_manifest_atomic(
                manifest,
                build_report(len(images), entries),
            )

            for image in images:

                key = image.name
                target = output_dir / (image.stem + ".png")

                predictions_path = (
                    detections_dir / (image.stem + ".json")
                    if detections_dir is not None
                    else None
                )

                started = False

                try:
                    fingerprint = input_fingerprint(
                        image,
                        predictions_path,
                    )

                    if not force and store.can_resume(
                        key,
                        fingerprint,
                        config_hash,
                        target,
                    ):
                        checkpoint = store.get(key)

                        entry = {
                            "image": key,
                            "status": "skipped",
                            "detections": checkpoint[
                                "detection_count"
                            ],
                            "output": target.name,
                        }

                    else:
                        store.mark_processing(
                            key,
                            fingerprint,
                            config_hash,
                        )

                        started = True

                        if (
                            detector_factory is not None
                            and detector is None
                        ):
                            detector = detector_factory()

                        predictions = process_image(
                            image,
                            target,
                            detections_path=predictions_path,
                            detector=detector,
                            confidence=confidence,
                            nms=nms,
                            size=size,
                        )

                        # Detect input changes during processing.
                        if input_fingerprint(
                            image,
                            predictions_path,
                        ) != fingerprint:
                            raise ValueError(
                                "Input changed during processing"
                            )

                        store.mark_completed(
                            key,
                            target,
                            len(predictions),
                        )

                        entry = {
                            "image": key,
                            "status": "ok",
                            "detections": len(predictions),
                            "output": target.name,
                        }

                except CheckpointError:
                    raise

                except (
                    OSError,
                    ValueError,
                    RuntimeError,
                    TypeError,
                    KeyError,
                    UnidentifiedImageError,
                ) as exc:

                    if started:
                        store.mark_failed(key, str(exc))

                    entry = {
                        "image": key,
                        "status": "error",
                        "error": str(exc),
                    }

                entries.append(entry)

                if (
                    len(entries) % MANIFEST_UPDATE_INTERVAL == 0
                    or len(entries) == len(images)
                ):
                    write_manifest_atomic(
                        manifest,
                        build_report(len(images), entries),
                    )

    return build_report(len(images), entries)
