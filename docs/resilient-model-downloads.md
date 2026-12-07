# Model integrity and resilient downloads

## Existing problems

Previously, cached model artifacts were accepted
if they existed and contained at least one byte.

Interrupted downloads, corrupted caches and
concurrent download attempts could cause failures.

## Architecture

The downloader separates:

- Streaming SHA-256 calculation.
- Cached artifact verification.
- Network transfer.
- Retry classification.
- Exclusive directory locking.
- Atomic artifact publication.
- CLI configuration.

## Integrity verification

Downloads are streamed in bounded chunks.

Expected file sizes are checked where available.
Maximum download sizes prevent oversized artifacts.

When a trusted SHA-256 checksum is supplied,
the downloaded content must match that checksum
before publication.

No unverified upstream checksums are embedded.

## Retry policy

Transient network failures are retried using
bounded exponential backoff.

Retryable HTTP status codes:

408, 429, 500, 502, 503, 504.

Permanent HTTP errors trigger mirror fallback.

Integrity failures reject the artifact and
allow fallback to another configured source.

## Atomic publication

Downloads are written to unique temporary files
inside the destination directory.

The temporary file is flushed and synchronized
before being closed and published with os.replace.

A failed transfer or integrity check does not
overwrite an existing destination file.

Temporary files are removed on handled failures.

## Concurrency protection

An exclusive directory named .download.lock
prevents cooperating downloader instances from
modifying the same model directory concurrently.

The lock is released when the operation completes
or raises a handled exception.

An abruptly terminated process may leave a stale lock.
Remove it manually only after confirming that no
downloader is still operating in that directory.

## CLI configuration

    visionforge download-model --timeout 30 --attempts 3

Trusted checksums can be supplied using:

    visionforge download-model --sha256 FILE=HASH

Replace FILE and HASH with an actual model filename
and an independently verified SHA-256 digest.

Multiple --sha256 options are supported.

## Verification strategy

Automated tests cover:

- Same-size file corruption.
- Truncated cached artifacts.
- Invalid checksums.
- Interrupted network streams.
- Retry exhaustion.
- HTTP mirror fallback.
- Oversized downloads.
- Failed atomic replacement.
- Concurrent download attempts.
- Cross-process lock contention.
- CLI argument forwarding.

## Limitations

SHA-256 verification requires a trusted checksum.
Without one, validation is limited to file size
and configured download limits.

The timeout applies to network operations,
not the entire download duration.

Retries restart the current artifact from scratch.

Atomic publication applies to individual artifacts,
not the complete model bundle.

Abrupt process termination may leave temporary
files and stale locks requiring manual recovery.

Network responses are simulated in automated tests.
Real upstream availability and full-size model
downloads require separate verification.

Physical power-loss durability is not established.
