"""Backend-independent tiled and multi-resolution object detection."""

from dataclasses import dataclass
from math import isfinite

from PIL import Image

from .tiling import (
    Tile,
    tile_plan,
    workload_summary,
    positive_integer,
    validate_overlap,
    validate_tile_limit,
)
from .fusion import (
    fuse_detections,
    validate_threshold,
    validate_candidate_limit,
    validate_detection,
)


DEFAULT_MAX_CALLS = 512
HARD_MAX_CALLS = 8192

DEFAULT_MAX_NETWORK_PIXELS = 128_000_000
HARD_MAX_NETWORK_PIXELS = 2_000_000_000

DEFAULT_MAX_REGION_PIXELS = 32_000_000
HARD_MAX_REGION_PIXELS = 128_000_000

MAX_INFERENCE_SIZE = 2048
MAX_INFERENCE_SCALES = 8


def validate_sizes(sizes):

    sizes = tuple(sizes)

    if not 1 <= len(sizes) <= MAX_INFERENCE_SCALES:
        raise ValueError(
            f"Expected 1 to {MAX_INFERENCE_SCALES} inference sizes"
        )

    for size in sizes:

        positive_integer(size, "Inference size")

        if (
            size < 32
            or size > MAX_INFERENCE_SIZE
            or size % 32
        ):
            raise ValueError(
                "Inference sizes must be between 32 and 2048 "
                "and divisible by 32"
            )

    if len(set(sizes)) != len(sizes):
        raise ValueError("Duplicate inference sizes")

    return sizes


def validate_unit_interval(value, name, allow_zero=False):

    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not isfinite(value)
        or value > 1
        or value < 0
        or (value == 0 and not allow_zero)
    ):
        raise ValueError(f"Invalid {name}")

    return float(value)


@dataclass(frozen=True)
class TiledInferenceOptions:

    tile_width: int = 640
    tile_height: int = 640
    overlap: float = 0.25

    inference_sizes: tuple | None = None

    include_full_image: bool = False

    fusion_method: str = "nms"
    fusion_threshold: float = 0.55

    max_tiles: int = 256
    max_calls: int = DEFAULT_MAX_CALLS
    max_network_pixels: int = DEFAULT_MAX_NETWORK_PIXELS
    max_candidates: int = 4096
    max_region_pixels: int = DEFAULT_MAX_REGION_PIXELS

    def __post_init__(self):

        positive_integer(self.tile_width, "Tile width")
        positive_integer(self.tile_height, "Tile height")

        validate_overlap(self.overlap)
        validate_tile_limit(self.max_tiles)
        validate_candidate_limit(self.max_candidates)
        validate_threshold(self.fusion_threshold)

        positive_integer(self.max_calls, "Maximum inference calls")

        if self.max_calls > HARD_MAX_CALLS:
            raise ValueError("Maximum inference calls exceeded")

        positive_integer(
            self.max_network_pixels,
            "Maximum network pixels",
        )

        if self.max_network_pixels > HARD_MAX_NETWORK_PIXELS:
            raise ValueError("Network pixel limit is too large")

        positive_integer(
            self.max_region_pixels,
            "Maximum source region pixels",
        )

        if self.max_region_pixels > HARD_MAX_REGION_PIXELS:
            raise ValueError(
                "Source region pixel limit is too large"
            )

        if type(self.include_full_image) is not bool:
            raise ValueError("Full-image option must be boolean")

        if self.fusion_method not in ("nms", "wbf"):
            raise ValueError("Unsupported fusion method")

        if self.inference_sizes is not None:

            object.__setattr__(
                self,
                "inference_sizes",
                validate_sizes(self.inference_sizes),
            )


class TiledDetector:
    """Sequential inference wrapper compatible with Detector protocol."""

    def __init__(self, detector, options=None):

        if not callable(getattr(detector, "detect", None)):
            raise TypeError("Detector must provide detect()")

        self.detector = detector

        self.options = (
            options
            if options is not None
            else TiledInferenceOptions()
        )

        if not isinstance(self.options, TiledInferenceOptions):
            raise TypeError("Invalid tiled inference options")

    def plan(self, image_width, image_height, size=416):

        options = self.options

        sizes = validate_sizes(
            options.inference_sizes
            if options.inference_sizes is not None
            else (size,)
        )

        tiles = tile_plan(
            image_width,
            image_height,
            tile_width=options.tile_width,
            tile_height=options.tile_height,
            overlap=options.overlap,
            max_tiles=options.max_tiles,
        )

        full_image_tile = Tile(
            0,
            0,
            image_width,
            image_height,
        )

        # Avoid duplicate inference when a single tile
        # already covers the complete image.

        full_pass = (
            options.include_full_image
            and full_image_tile not in tiles
        )

        summary = workload_summary(
            image_width,
            image_height,
            tiles,
            inference_sizes=sizes,
            include_full_image=full_pass,
        )

        if summary["inference_calls"] > options.max_calls:

            raise ValueError(
                f"Inference plan requires "
                f"{summary['inference_calls']} calls; "
                f"configured limit is {options.max_calls}"
            )

        if (
            summary["network_input_pixels"]
            > options.max_network_pixels
        ):
            raise ValueError(
                "Inference plan exceeds network pixel budget"
            )

        regions = (
            tiles + (full_image_tile,)
            if full_pass
            else tiles
        )

        largest_region = max(
            region.area for region in regions
        )

        if largest_region > options.max_region_pixels:
            raise ValueError(
                f"Source region requires {largest_region} pixels; "
                f"configured limit is {options.max_region_pixels}"
            )

        summary["largest_region_pixels"] = largest_region

        return regions, summary

    def detect(
        self,
        image,
        confidence=0.5,
        nms=0.4,
        size=416,
    ):

        if not isinstance(image, Image.Image):
            raise TypeError("Expected a Pillow image")

        confidence = validate_unit_interval(
            confidence,
            "confidence",
        )

        nms = validate_unit_interval(
            nms,
            "NMS threshold",
            allow_zero=True,
        )

        image_width, image_height = image.size

        regions, summary = self.plan(
            image_width,
            image_height,
            size,
        )

        candidates = []
        raw_count = 0

        from .tiling import map_detection_to_image

        for region in regions:

            with image.crop(region.crop_box) as cropped:

                for inference_size in summary["inference_sizes"]:

                    predictions = self.detector.detect(
                        cropped,
                        confidence,
                        nms,
                        inference_size,
                    )

                    for prediction in predictions:

                        raw_count += 1

                        if raw_count > self.options.max_candidates:

                            raise ValueError(
                                "Inference candidate budget exceeded"
                            )

                        validate_detection(prediction)

                        if prediction.confidence < confidence:
                            continue

                        mapped = map_detection_to_image(
                            prediction,
                            region,
                            image_width,
                            image_height,
                        )

                        if mapped is not None:
                            candidates.append(mapped)

        return fuse_detections(
            candidates,
            method=self.options.fusion_method,
            threshold=self.options.fusion_threshold,
            max_candidates=self.options.max_candidates,
        )
