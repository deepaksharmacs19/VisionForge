# YOLOv3 inference correctness

## Root causes

The detector receives RGB images from Pillow.
Using swapRB=True incorrectly reverses the red
and blue channels during tensor preprocessing.

OpenCV Darknet Region outputs contain class scores
that already incorporate objectness. Multiplying
them by objectness again reduces valid confidence
scores incorrectly.

## Implementation

- Preserve RGB channel ordering.
- Use OpenCV Region class scores directly.
- Validate output tensor dimensions.
- Validate model class counts.
- Reject non-finite tensor values.
- Reject invalid probability values.
- Ignore degenerate bounding boxes.
- Support singleton batch dimensions.
- Preserve class-aware nonmaximum suppression.

## Confidence example

Objectness: 0.75
Conditional class probability: 0.80
Region class score: 0.60

Previous confidence: 0.45
Correct confidence: 0.60

At a confidence threshold of 0.50, the previous
implementation incorrectly rejects the detection.

## Regression coverage

Detector contract tests cover confidence thresholds,
class selection, malformed tensors, invalid scores,
empty predictions, bounding-box mapping and NMS.

OpenCV integration tests verify actual tensor
normalization, channel ordering and grayscale
image conversion.

## Limitations

Model forward execution is mocked in these tests.
The tests do not establish full-model accuracy.

The confidence interpretation applies specifically
to the OpenCV Darknet Region backend.

Aspect-ratio-preserving letterbox preprocessing
is outside the scope of this contribution.

## Reference

https://github.com/opencv/opencv/blob/4.12.0/modules/dnn/src/layers/region_layer.cpp
