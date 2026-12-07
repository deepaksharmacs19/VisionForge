# Memory-bounded parallel batch processing

## Motivation

Sequential batch processing cannot exploit independent
image annotation tasks concurrently.

Submitting an entire dataset to an executor can also
create excessive numbers of queued tasks.

The parallel scheduler provides bounded submission,
worker-local inference and deterministic result ordering.

## Architecture

The implementation separates:

- Input discovery.
- Lazy task consumption.
- Bounded task scheduling.
- Worker-local detector construction.
- Image annotation.
- Result ordering.
- Manifest generation.

## Backpressure

The scheduler consumes input items lazily and maintains
at most max_in_flight tracked futures.

New tasks are submitted after completed tasks have
been collected.

This prevents unbounded executor queue growth.

## Detector ownership

A detector factory constructs one detector instance
per participating worker thread.

Each detector is reused within its owning thread.

Shared detector instances are rejected when multiple
workers are requested.

Factories must return independent detector instances.

## Configuration

Sequential execution remains the default.

Supported worker counts range from 1 to 16.

The default outstanding-task limit is twice the
configured worker count.

The maximum supported outstanding-task limit is 256.

## Usage

Offline parallel annotation:

    visionforge batch images --output-dir output --detections-dir predictions --workers 4 --max-in-flight 8

Parallel model inference:

    visionforge batch images --output-dir output --workers 2 --max-in-flight 4

Begin with a small number of model workers because
each worker may load a separate model into memory.

## Failure handling

Recoverable per-image failures are recorded without
preventing other images from being processed.

Unexpected scheduler exceptions propagate to the caller.

Queued tasks are cancelled during exceptional shutdown.

Running tasks finish before executor shutdown completes.

## Determinism

Manifest entries retain the original discovery order,
regardless of worker completion order.

Offline equivalence tests compare generated artifacts
between sequential and parallel execution.

## Benchmark

Run the reusable benchmark harness:

    python benchmarks/parallel_batch.py --images 100 --workers 1 2 4 8 --repeats 3

The benchmark reports:

- Median, minimum and maximum execution time.
- Images processed per second.
- Speedup relative to sequential processing.
- Parallel efficiency.
- SHA-256 artifact equivalence.
- Python and platform information.

Generated datasets and outputs are stored in temporary
directories and removed after execution.

## Verification

Tests cover bounded outstanding work, backpressure,
concurrent worker execution, detector ownership,
exception propagation, lazy input consumption,
deterministic ordering and CLI configuration.

## Limitations

Bounded task submission is not a strict process-wide
memory limit.

Image discovery and accumulated manifest entries
still require memory proportional to dataset size.

Each inference worker may allocate its own model and
intermediate tensors.

OpenCV internal threading can introduce oversubscription.

Actual model inference throughput depends on hardware,
image dimensions and model configuration.

The benchmark measures offline annotation and does not
establish real-model inference speedup.

Peak native memory usage is not measured.

This independent contribution does not incorporate
the separate transactional publication proposal.
