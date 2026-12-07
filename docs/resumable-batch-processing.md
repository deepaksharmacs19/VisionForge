# Resumable batch processing

## Motivation

Interrupted batch annotation previously required
reprocessing the entire input dataset.

Resumable processing introduces persistent checkpoints
and content-based invalidation of completed work.

## Architecture

The implementation uses SQLite from the Python
standard library without additional dependencies.

Each checkpoint records:

- Image identifier.
- Input content fingerprint.
- Processing configuration fingerprint.
- Processing status.
- Output image and metadata checksums.
- Detection count.
- Processing attempt count.
- Error information and update timestamp.

SQLite uses write-ahead logging and full synchronization.

## State transitions

A task enters the processing state before annotation.

After output generation and integrity calculation,
the task transitions to completed.

Handled processing failures transition to failed.

Failed and interrupted tasks are eligible for retry.

## Cache invalidation

Completed work is reusable only when its input,
configuration and output fingerprints match.

Invalidation includes changes to:

- Source image content.
- Offline prediction metadata.
- Inference parameters.
- Model identity.
- Model weights, labels and configuration.
- Source-code fingerprints.
- Relevant package versions.
- Generated output artifacts.

The source fingerprint also supports execution
without installed package metadata.

## Usage

Resume offline annotation:

    visionforge batch images --output-dir output --detections-dir predictions --resume

Resume model inference:

    visionforge batch images --output-dir output --resume

Force reprocessing:

    visionforge batch images --output-dir output --resume --force-reprocess

Standard batch execution remains available without
the resume option.

## Persistent storage

The output directory contains:

    .batch-checkpoints.sqlite3
    manifest.json

SQLite is the authoritative checkpoint store.

Manifest publication occurs initially, every 25
processed or skipped entries, and at completion.

Each manifest replacement is atomic at file level.

Following an interruption, the manifest can lag
behind the database.

## Session coordination

An exclusive directory lock prevents cooperating
resumable batch sessions from sharing an output directory.

Abrupt termination can leave an abandoned lock.

After confirming that no writer remains active,
remove the abandoned lock using PowerShell:

    Remove-Item -LiteralPath "output/.batch-session.lock"

Then repeat the original resume command.

Preserve the checkpoint database and its SQLite
auxiliary files during recovery.

## Verification

Regression tests cover:

- Checkpoint persistence.
- Invalid state transitions.
- Content-based cache invalidation.
- Corrupted and missing output artifacts.
- Configuration and model changes.
- Missing package metadata.
- A 100-image selective reprocessing workflow.
- Real subprocess termination.
- Partial artifact recovery.
- Stale manifest recovery.
- Repeated idempotent resume.
- Filesystem collision protection.

## Limitations

Resume processing is sequential in this independent
contribution.

The task queue and output manifest require memory
proportional to dataset size.

Periodic full manifest replacement reduces but does
not eliminate cumulative manifest-writing overhead.

Input and model files must remain stable during
processing.

The session lock coordinates resumable sessions only,
not unrelated external writers or standard batches.

Process-crash recovery does not establish physical
power-loss durability.

Image and metadata publication is not transactional
in this independent contribution.

Removed input files may leave historical checkpoints
and output artifacts.

Large-scale performance and real-model throughput
require separate benchmarking.
