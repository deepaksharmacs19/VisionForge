"""Class-aware fusion of detections from overlapping inference regions."""

from dataclasses import dataclass, field
from math import isfinite, fsum

from .geometry import iou, suppress_overlaps
from .schema import Detection


DEFAULT_MAX_CANDIDATES = 4096
HARD_MAX_CANDIDATES = 16384


def validate_threshold(threshold):

    if (
        isinstance(threshold, bool)
        or not isinstance(threshold, (int, float))
        or not isfinite(threshold)
        or not 0 < threshold <= 1
    ):
        raise ValueError("Fusion IoU must be in (0, 1]")

    return float(threshold)


def validate_candidate_limit(limit):

    if (
        type(limit) is not int
        or not 1 <= limit <= HARD_MAX_CANDIDATES
    ):
        raise ValueError(
            f"Candidate limit must be between 1 "
            f"and {HARD_MAX_CANDIDATES}"
        )


def validate_detection(detection):

    if not isinstance(detection, Detection):
        raise TypeError("Expected Detection instances")

    if any(type(value) is not int for value in detection.box):
        raise ValueError("Bounding-box coordinates must be integers")

    if not isfinite(detection.confidence):
        raise ValueError("Confidence must be finite")

    return detection


def collect_candidates(detections, limit):

    validate_candidate_limit(limit)

    candidates = []

    for detection in detections:

        if len(candidates) >= limit:
            raise ValueError(
                f"Detection candidate limit exceeded: {limit}"
            )

        candidates.append(validate_detection(detection))

    return candidates


def box_corners(box):

    x, y, width, height = box

    return x, y, x + width, y + height


@dataclass
class FusionCluster:

    label: str
    members: list = field(default_factory=list)
    representative: tuple = field(init=False, default=())

    def add(self, detection):

        if detection.label != self.label:
            raise ValueError("Cannot fuse different classes")

        self.members.append(detection)

        corners = [
            box_corners(item.box)
            for item in self.members
        ]

        weights = [
            item.confidence
            for item in self.members
        ]

        total = fsum(weights)

        if total == 0:
            weights = [1.0] * len(self.members)
            total = float(len(self.members))

        averaged = [
            fsum(
                corner[axis] * weight
                for corner, weight in zip(corners, weights)
            ) / total
            for axis in range(4)
        ]

        left, top, right, bottom = averaged

        self.representative = (
            left,
            top,
            right - left,
            bottom - top,
        )

    def to_detection(self):

        x, y, width, height = self.representative

        left = round(x)
        top = round(y)
        right = round(x + width)
        bottom = round(y + height)

        return Detection(
            label=self.label,
            confidence=max(
                item.confidence
                for item in self.members
            ),
            box=(
                left,
                top,
                max(1, right - left),
                max(1, bottom - top),
            ),
        )


def weighted_box_fusion(
    detections,
    threshold=0.55,
    *,
    max_candidates=DEFAULT_MAX_CANDIDATES,
):
    """Greedy confidence-weighted fusion with max-score confidence."""

    threshold = validate_threshold(threshold)

    candidates = collect_candidates(
        detections,
        max_candidates,
    )

    ranked = sorted(
        candidates,
        key=lambda item: -item.confidence,
    )

    clusters_by_label = {}
    clusters = []

    for detection in ranked:

        class_clusters = clusters_by_label.setdefault(
            detection.label, []
        )

        selected = None
        best_overlap = -1.0

        for cluster in class_clusters:

            overlap = iou(
                detection.box,
                cluster.representative,
            )

            if (
                overlap >= threshold
                and overlap > best_overlap
            ):
                selected = cluster
                best_overlap = overlap

        if selected is None:

            selected = FusionCluster(detection.label)

            class_clusters.append(selected)
            clusters.append(selected)

        selected.add(detection)

    results = [
        cluster.to_detection()
        for cluster in clusters
    ]

    return sorted(
        results,
        key=lambda item: -item.confidence,
    )


def fuse_detections(
    detections,
    *,
    method="nms",
    threshold=0.55,
    max_candidates=DEFAULT_MAX_CANDIDATES,
):

    threshold = validate_threshold(threshold)

    if method == "wbf":

        return weighted_box_fusion(
            detections,
            threshold,
            max_candidates=max_candidates,
        )

    if method == "nms":

        candidates = collect_candidates(
            detections,
            max_candidates,
        )

        return suppress_overlaps(
            candidates,
            threshold,
        )

    raise ValueError(f"Unknown fusion method: {method}")
