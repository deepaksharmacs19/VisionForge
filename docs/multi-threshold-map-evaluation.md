# Multi-threshold object detection evaluation

## Overview

VisionForge provides confidence-ranked Average Precision
and mean Average Precision evaluation across multiple
intersection-over-union thresholds.

The existing single-image and dataset evaluation
commands remain unchanged.

## Evaluation protocol

Predictions are grouped by object class and ranked by
descending confidence.

Equal confidence values are resolved by image identifier
and original prediction position.

Matching is restricted to the same class and image.

Each ground-truth object can be assigned to at most
one prediction at each IoU threshold.

The eligible unmatched object with the highest IoU
is selected. Equal overlaps preserve annotation order.

## Intersection over union

IoU is the intersection area divided by the union area.

A prediction qualifies when its overlap is greater than
or equal to the configured threshold.

The default thresholds are 0.50 through 0.95 inclusive,
with increments of 0.05.

## Precision and recall

Cumulative true and false positives are calculated
along the ranked prediction sequence.

Precision is TP divided by TP plus FP.

Recall is TP divided by the number of ground-truth
objects.

Duplicate predictions cannot claim an already matched
ground-truth object and are counted as false positives.

A false positive occurring after full recall does not
necessarily reduce interpolated AP.

## Average precision

The precision envelope is constructed using the maximum
precision observed at each position or any later position.

AP is calculated using 101 equally spaced recall points
between zero and one.

Unreachable recall points contribute zero precision.

The dataset-level mAP is the macro average over classes
with ground-truth annotations and configured thresholds.

Classes without ground truth have undefined AP and
are excluded from the macro average.

Their false-positive counts remain visible.

## Supported metrics

- AP at each configured threshold.
- Per-class mean AP.
- Dataset-level mAP.
- AP and mAP at IoU 0.50.
- AP and mAP at IoU 0.75.
- AP and mAP over the standard 0.50:0.95 thresholds.
- True positives, false positives and false negatives.
- Micro precision and recall.
- Per-class F1 scores.
- Optional precision-recall curves.

Standard metric fields are null when their required
thresholds have not been evaluated.

## Overlap caching

Bounding-box overlaps are calculated once per
prediction and same-image ground-truth candidate.

Only overlaps meeting the minimum configured
threshold are retained.

Candidate lists are ordered by decreasing IoU,
then by original annotation position.

Each threshold uses independent matching state.

For D predictions and G same-class truth candidates
per image, overlap construction requires O(D*G)
geometric calculations in the worst case.

The cache can require O(D*G) additional storage
for densely overlapping candidates.

Actual matching costs depend on candidate density,
threshold count and matching outcomes.

## CLI usage

Default evaluation:

    visionforge eval-map --predictions predictions.json --truth truth.json

Custom thresholds:

    visionforge eval-map --predictions predictions.json --truth truth.json --iou-thresholds 0.50 0.75

Export reports:

    visionforge eval-map --predictions predictions.json --truth truth.json --curves --json-out output/metrics.json --csv-out output/metrics.csv

Both input files use the existing image-keyed
VisionForge dataset format.

Prediction and ground-truth image identifiers must match.

## Report format

JSON reports contain dataset metrics, class metrics
and optional precision-recall curves.

CSV reports contain one dataset row per threshold
and one class row per class and threshold.

Undefined AP values are represented as null in JSON
and empty fields in CSV.

Individual report files are published using atomic
replacement.

Input overwrite and conflicting destinations are rejected.

CSV class labels are preserved without modification.
Import untrusted labels as text when using spreadsheets.

## Numerical verification

The independent reference evaluator uses integer
pixel-set intersection and union calculations.

Rational arithmetic and brute-force interpolation
provide an alternative numerical verification path.

Regression tests include:

- Perfect and missing detections.
- Localization sensitivity.
- Duplicate detection handling.
- Confidence ranking.
- Equal-confidence determinism.
- Class macro averaging.
- Partial recall interpolation.
- Invalid input rejection.
- 100 seeded randomized differential datasets.
- Translation and rank-preserving invariance checks.
- JSON and CSV reporting.
- Cached versus uncached equivalence.
- Geometric calculation counts.

## Performance benchmark

Run the reproducible synthetic benchmark:

    python benchmarks/map_evaluation.py --images 1000 --objects 30 --repeats 3

The harness compares cached and uncached evaluation
using identical generated annotations.

Execution order alternates between repetitions.

All generated reports must be equivalent.

Reported values include median runtime, throughput
and relative speedup.

## Limitations

This implementation uses COCO-style 101-point
interpolation but is not a complete implementation
of the official COCO evaluation protocol.

Crowd annotations, ignored regions, area ranges
and maximum detections per image are not supported.

The numerical reference evaluator is independent
but is not an official external COCO oracle.

Caching trades additional memory for fewer geometric
calculations.

Peak memory consumption is not measured by the benchmark.

Synthetic benchmark metrics do not represent real-model
accuracy.

Individual report replacement does not provide a
transaction spanning both JSON and CSV files.
