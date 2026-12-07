# Adaptive letterbox preprocessing

## Problem

The existing inference pipeline stretches input images
to a fixed square resolution. This changes the aspect
ratio of objects in non-square images.

## Architecture

The preprocessing module separates image resizing,
padding and coordinate transformations from inference.

LetterboxTransform records:

- Original image dimensions.
- Model input dimensions.
- Actual resized dimensions.
- Horizontal and vertical scale factors.
- Left, right, top and bottom padding.

## Coordinate transformation

The resize scale is calculated using the minimum
of the target-width and target-height ratios.

Separate effective scale factors account for integer
rounding of the resized dimensions.

Predicted bounding boxes are transformed back into
original image coordinates by removing padding and
applying the inverse scale factors.

Boxes entirely within padding are discarded.
Partially overlapping boxes are clipped.

## Usage

Single-image inference:

    visionforge annotate photo.jpg --output result.png --preprocessing letterbox

Batch inference:

    visionforge batch images --output-dir output --preprocessing letterbox

Image verification:

    visionforge check-image photo.jpg --expect-label person --preprocessing letterbox

The default preprocessing mode remains stretch
for backward compatibility.

## Verification

Regression tests cover:

- Landscape, portrait and square images.
- Asymmetric padding.
- Extreme aspect ratios.
- Non-square target resolutions.
- Invalid dimensions.
- Normalized YOLO coordinates.
- Bounding-box clipping.
- Padding-only detections.
- 1000 deterministic randomized coordinate checks.
- Real OpenCV tensor preprocessing.
- Class-aware nonmaximum suppression.
- CLI option forwarding.

## Design trade-offs

Letterbox preprocessing preserves aspect ratio subject
to integer pixel rounding, but introduces padded regions.

Padding uses a constant RGB value of 114.

The implementation uses bilinear interpolation.

The existing square model input resolution is preserved.

## Limitations

These tests validate geometric correctness and actual
OpenCV preprocessing, but model outputs are simulated.

Accuracy and inference performance must be measured
using real models and independently labeled datasets.

Letterbox preprocessing is not guaranteed to improve
accuracy for every model or dataset.
