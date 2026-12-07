# Transactional annotation output

## Problem statement

An annotation produces two related artifacts:

- Annotated image.
- JSON detection metadata.

Writing these artifacts independently can leave
inconsistent outputs after a process interruption.

## Transaction architecture

The transaction engine implements:

- Exclusive writer coordination.
- Staged image and metadata generation.
- Persistent transaction journals.
- SHA-256 verification of staged artifacts.
- Backup creation and integrity verification.
- Atomic replacement of individual files.
- Recoverable publication and rollback.
- Idempotent recovery operations.

## Transaction state machine

Prepared:

Both new artifacts and any required backups have
been written before publication begins.

Committed:

Both new artifacts have been published successfully.

Rolling-back:

Restoration of the previous output state has started.

Rolled-back:

Previous artifacts have been restored, or newly
created artifacts have been removed.

Recovery resumes the appropriate operation according
to the persisted journal state.

## Transaction storage

For an output named result.png, temporary state
is stored in:

    .result.annotation-transaction/

Writer coordination uses:

    .result.annotation-lock/

Transaction directories are removed following
successful commit or rollback.

## Recovery commands

Complete an interrupted annotation:

    visionforge recover output/result.png

Restore the previous output state:

    visionforge recover output/result.png --rollback

Committed transactions cannot be rolled back.

## Abandoned writer locks

Abrupt process termination may leave an abandoned
annotation lock.

Confirm that no annotation writer is operating on
the affected output before removing this lock.

On Windows PowerShell:

    Remove-Item -LiteralPath "output/.result.annotation-lock"

Then execute the appropriate recovery command.

Do not remove the transaction directory itself
because it contains recovery artifacts.

## Collision prevention

The processing pipeline rejects output paths that
alias input images or prediction metadata.

The check-image command also protects truth data.

The batch pipeline reserves the manifest stem to
prevent collisions with its report.

## Verification

Tests cover:

- Successful PNG and JPEG publication.
- Replacement of existing outputs.
- Failures at transaction boundaries.
- Idempotent recovery.
- Rollback of existing and new artifacts.
- Corrupted staged artifacts.
- Corrupted and missing backups.
- Invalid transaction journals.
- Writer lock contention.
- Interrupted rollback.
- Unexpected transaction entries.
- Real subprocess termination.
- CLI recovery and rollback.
- Input and output path collisions.

## Guarantees and limitations

The transaction engine provides recoverable
consistency for cooperating writers.

Individual file replacement is atomic, but the
image and JSON files are not simultaneously atomic.

Readers may observe an intermediate output state
while publication or recovery is in progress.

Process-crash recovery may require manual removal
of an abandoned writer lock.

Physical power-loss durability is not established,
particularly on Windows where directory syncing
is not implemented.

The engine does not protect against arbitrary
external modifications during a transaction.

Batch manifest publication remains outside the
individual annotation transaction boundary.
