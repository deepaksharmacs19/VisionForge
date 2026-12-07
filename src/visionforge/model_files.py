"""Resilient model downloads with integrity verification."""

import hashlib
import http.client
import math
import os
import re
import tempfile
import time

from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen


MODEL_FILES = {
    "yolov3.cfg": (
        "https://raw.githubusercontent.com/pjreddie/darknet/master/cfg/yolov3.cfg",
    ),
    "yolov3.weights": (
        "https://data.pjreddie.com/files/yolov3.weights",
        "https://github.com/AlexeyAB/darknet/releases/download/darknet_yolo_v3_optimal/yolov3.weights",
    ),
    "coco.names": (
        "https://raw.githubusercontent.com/pjreddie/darknet/master/data/coco.names",
    ),
}

EXPECTED_WEIGHTS_BYTES = 248_007_048
CHUNK_SIZE = 1024 * 1024
SMALL_MODEL_FILE_LIMIT = 1024 * 1024

RETRYABLE_HTTP_CODES = {408, 429, 500, 502, 503, 504}


class IntegrityError(ValueError):
    """Downloaded or cached artifact failed verification."""


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()

    with path.open("rb") as stream:
        while chunk := stream.read(CHUNK_SIZE):
            digest.update(chunk)

    return digest.hexdigest()


def normalize_checksum(checksum):
    if checksum is None:
        return None

    if not isinstance(checksum, str):
        raise ValueError("SHA-256 checksum must be a string")

    if not re.fullmatch(r"[0-9a-fA-F]{64}", checksum):
        raise ValueError("Invalid SHA-256 checksum")

    return checksum.lower()


def validate_download_options(timeout, attempts):
    if (
        isinstance(timeout, bool)
        or not isinstance(timeout, (int, float))
        or not math.isfinite(timeout)
        or timeout <= 0
        or timeout > 300
    ):
        raise ValueError("Timeout must be in (0, 300] seconds")

    if type(attempts) is not int or not 1 <= attempts <= 10:
        raise ValueError("Attempts must be between 1 and 10")


def verify_model_file(
    path,
    expected_size=None,
    expected_sha256=None,
    max_bytes=None,
):
    expected_sha256 = normalize_checksum(expected_sha256)

    if not path.is_file():
        return False

    size = path.stat().st_size

    if size <= 0:
        return False

    if expected_size is not None and size != expected_size:
        return False

    if max_bytes is not None and size > max_bytes:
        return False

    if expected_sha256 is not None:
        return sha256_file(path) == expected_sha256

    return True


def _download_once(
    target,
    url,
    expected_size,
    expected_sha256,
    timeout,
    max_bytes,
):
    partial = None
    digest = hashlib.sha256()
    downloaded_bytes = 0

    try:
        request = Request(
            url,
            headers={
                "User-Agent": "VisionForge model downloader"
            },
        )

        with tempfile.NamedTemporaryFile(
            mode="wb",
            prefix=target.name + ".",
            suffix=".part",
            dir=target.parent,
            delete=False,
        ) as output:

            partial = Path(output.name)

            with urlopen(request, timeout=timeout) as response:

                while chunk := response.read(CHUNK_SIZE):

                    downloaded_bytes += len(chunk)

                    if (
                        max_bytes is not None
                        and downloaded_bytes > max_bytes
                    ):
                        raise IntegrityError(
                            "unexpected file size: "
                            "download exceeds permitted limit"
                        )

                    output.write(chunk)
                    digest.update(chunk)

            if (
                downloaded_bytes == 0
                or (
                    expected_size is not None
                    and downloaded_bytes != expected_size
                )
            ):
                raise IntegrityError(
                    f"unexpected file size {downloaded_bytes} bytes "
                    f"(expected {expected_size})"
                )

            if (
                expected_sha256 is not None
                and digest.hexdigest() != expected_sha256
            ):
                raise IntegrityError("SHA-256 checksum mismatch")

            output.flush()
            os.fsync(output.fileno())

        # Close the temporary file before replacing it on Windows.
        os.replace(partial, target)

    finally:
        if partial is not None:
            partial.unlink(missing_ok=True)


def _download_with_fallback(
    target: Path,
    urls: tuple[str, ...],
    expected_size: int | None = None,
    *,
    expected_sha256=None,
    timeout=30,
    attempts=3,
    max_bytes=None,
) -> str:

    validate_download_options(timeout, attempts)
    expected_sha256 = normalize_checksum(expected_sha256)

    if max_bytes is None:
        max_bytes = expected_size

    failures = []

    for url in urls:

        for attempt in range(1, attempts + 1):

            print(
                f"Downloading {target.name}: "
                f"attempt {attempt}/{attempts} from {url}",
                flush=True,
            )

            retryable = False

            try:
                _download_once(
                    target,
                    url,
                    expected_size,
                    expected_sha256,
                    timeout,
                    max_bytes,
                )

                return url

            except HTTPError as exc:
                retryable = exc.code in RETRYABLE_HTTP_CODES
                failures.append(f"{url}: HTTP {exc.code}")
                exc.close()

            except (
                URLError,
                TimeoutError,
                ConnectionError,
                http.client.HTTPException,
            ) as exc:
                retryable = True
                failures.append(f"{url}: {exc}")

            except IntegrityError as exc:
                failures.append(f"{url}: {exc}")

            if not retryable or attempt == attempts:
                break

            delay = min(8, 2 ** (attempt - 1))

            print(f"Retrying in {delay} seconds", flush=True)

            time.sleep(delay)

    raise RuntimeError(
        f"Could not download {target.name}. Sources tried: "
        + " | ".join(failures)
    )


def download_model(
    destination: Path,
    *,
    checksums=None,
    timeout=30,
    attempts=3,
) -> None:

    validate_download_options(timeout, attempts)

    checksums = dict(checksums or {})

    unknown_files = set(checksums) - set(MODEL_FILES)

    if unknown_files:
        raise ValueError(
            f"Unknown model artifacts: {sorted(unknown_files)}"
        )

    checksums = {
        name: normalize_checksum(checksum)
        for name, checksum in checksums.items()
    }

    destination.mkdir(parents=True, exist_ok=True)

    lock = destination / ".download.lock"

    try:
        lock.mkdir()

    except FileExistsError as exc:
        raise RuntimeError(
            "Another model download is active, "
            "or a stale download lock exists."
        ) from exc

    try:
        for filename, urls in MODEL_FILES.items():

            target = destination / filename

            expected_size = (
                EXPECTED_WEIGHTS_BYTES
                if filename == "yolov3.weights"
                else None
            )

            max_bytes = (
                expected_size
                if expected_size is not None
                else SMALL_MODEL_FILE_LIMIT
            )

            expected_sha256 = checksums.get(filename)

            if verify_model_file(
                target,
                expected_size,
                expected_sha256,
                max_bytes,
            ):
                print(f"Verified cached model: {target}")
                continue

            if target.exists():
                print(
                    f"Invalid cached model detected: {target}",
                    flush=True,
                )

            _download_with_fallback(
                target,
                urls,
                expected_size,
                expected_sha256=expected_sha256,
                timeout=timeout,
                attempts=attempts,
                max_bytes=max_bytes,
            )

    finally:
        lock.rmdir()
