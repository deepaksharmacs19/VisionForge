# Multi-scale and tiled object detection

## Overview

High-resolution images may contain objects that become
difficult to detect after resizing the complete image
to a fixed network input resolution.

VisionForge supports optional overlapping tiled inference
and multiple inference resolutions through a reusable
detector wrapper.

The default detection pipeline remains unchanged.

## Architecture

The implementation separates:

- Sliding-window geometry.
- Tile coverage and workload planning.
- Backend-independent inference orchestration.
- Local-to-global coordinate reconstruction.
- Class-aware detection fusion.
- Resource budget enforcement.

The wrapper implements the existing Detector protocol.

No additional dependencies are required.

## Tile generation

Images are divided into rectangular overlapping regions.

Stride is calculated from the tile dimension and overlap.

The final window along each axis is aligned to the
image boundary, preventing uncovered pixels.

Consequently, the final overlap can exceed the requested
overlap fraction.

Tile generation is deterministic and row-major.

Images smaller than the configured tile dimensions
produce a single appropriately sized tile.

Excessive tile counts are rejected before allocating
the complete coordinate sequence.

## Coordinate reconstruction

Backend predictions must use pixel coordinates relative
to the image region supplied to detect().

Each prediction is clipped to its local region.

The tile origin is added to reconstruct original-image
coordinates.

Invalid or completely out-of-bounds detections are
discarded or rejected as appropriate.

Overlapping regions help preserve objects near internal
tile boundaries but cannot guarantee complete visibility.

## Multi-scale inference

Each region can be evaluated at multiple network input
resolutions.

An optional full-image pass preserves additional context.

The full-image pass is omitted when the tile plan already
contains the complete image.

Network sizes must be divisible by 32 and remain within
the configured implementation limits.

## Global nonmaximum suppression

NMS processes predictions in descending confidence order.

Overlapping detections of the same class are suppressed
when their IoU exceeds the configured threshold.

Predictions belonging to different classes are preserved.

## Weighted Box Fusion

The alternative weighted fusion implementation groups
same-class predictions using greedy IoU-based clustering.

Bounding-box corners are averaged using confidence weights.

The final confidence equals the maximum cluster confidence.

When all confidence values are zero, equal weights are used.

Weighted fusion accepts overlaps greater than or equal
to the configured threshold.

This is a custom weighted fusion implementation rather
than an exact reproduction of a third-party WBF library.

## Resource protection

Default limits:

- 256 tiles.
- 512 inference calls.
- 128 million cumulative network input pixels.
- 32 million pixels in an individual source region.
- 4096 raw detection candidates.

Hard limits:

- 4096 tiles.
- 8192 inference calls.
- Eight inference resolutions.
- Maximum network dimension of 2048 pixels.
- Two billion cumulative network input pixels.
- 128 million pixels per source region.
- 16384 detection candidates.

Tile, call, network pixel and region budgets are
validated before the wrapper invokes backend detection.

The raw detection budget is enforced while consuming
backend predictions.

These limits are workload safeguards, not strict RAM
or execution-time guarantees.

## CLI usage

Basic tiled annotation:

    visionforge annotate image.jpg --output output/result.png --tiled

Overlapping rectangular tiles:

    visionforge annotate image.jpg --output output/result.png --tiled --tile-width 640 --tile-height 480 --tile-overlap 0.25

Multi-scale inference:

    visionforge annotate image.jpg --output output/result.png --tiled --inference-sizes 320 416 608 --include-full-image

Weighted fusion:

    visionforge annotate image.jpg --output output/result.png --tiled --fusion-method wbf --fusion-iou 0.55

Tiled batch processing:

    visionforge batch images --output-dir output --tiled

Expected-label verification:

    visionforge check-image image.jpg --expect-label car --tiled

Custom resource protection:

    visionforge annotate image.jpg --output output/result.png --tiled --max-region-pixels 16000000 --max-inference-calls 100

Tiled options require the --tiled flag.

Offline prediction files cannot be combined with tiled
model inference.

## Synthetic evaluation

The benchmark creates a controlled image containing
three small colored markers.

A simplified detector evaluates marker visibility
after resizing each image region.

The benchmark compares:

- Traditional full-image inference.
- Overlapping tiled inference.
- Multi-scale tiled inference with a full-image pass.

Run:

    python benchmarks/tiled_detection.py --repeats 3

The report includes inference call counts, runtime,
prediction coordinates, precision, recall and F1.

The synthetic detector demonstrates resolution loss.
It does not measure trained YOLO model performance.

## Regression testing

Tests cover:

- Deterministic tile generation.
- 100 randomized complete pixel-coverage scenarios.
- Boundary-aligned windows.
- Coordinate reconstruction and clipping.
- Global class-aware NMS.
- Confidence-weighted box fusion.
- Multi-resolution backend invocation.
- Duplicate full-image pass prevention.
- Cross-tile duplicate suppression.
- Resource budget enforcement.
- Invalid configuration rejection.
- Backend failure propagation.
- Annotate, batch and check-image CLI integration.
- Controlled small-object benchmark correctness.

## Limitations

Inference is sequential in this independent contribution.

Model weights and source images can allocate memory
before wrapper workload validation.

Backend inference and its returned prediction list
may allocate additional memory.

Global NMS and greedy weighted fusion have quadratic
worst-case computational complexity.

Overlapping tiles may create truncated or duplicate
predictions, and overlap-based fusion cannot resolve
every boundary case.

Tiled inference can increase latency substantially.

Actual detection accuracy depends on the model,
dataset, object dimensions and selected tile parameters.

Real YOLO accuracy, throughput and peak memory
consumption require separate evaluation.

This contribution does not incorporate the independent
parallel inference or adaptive letterbox proposals.
