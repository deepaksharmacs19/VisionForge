"""Sliding-window geometry for high-resolution object detection."""

from dataclasses import dataclass
from math import isfinite

from .geometry import clip_box
from .schema import Detection


DEFAULT_MAX_TILES = 256
HARD_MAX_TILES = 4096


def positive_integer(value, name):
    if type(value) is not int or value <= 0:
        raise ValueError(f"{name} must be a positive integer")

    return value


def validate_overlap(overlap):
    if isinstance(overlap, bool):
        raise ValueError("Overlap must be numeric")

    if not isinstance(overlap, (int, float)):
        raise ValueError("Overlap must be numeric")

    if not isfinite(overlap) or not 0 <= overlap < 1:
        raise ValueError("Overlap must be in [0, 1)")

    return float(overlap)


@dataclass(frozen=True)
class Tile:
    """An image region using original-image pixel coordinates."""

    x: int
    y: int
    width: int
    height: int

    def __post_init__(self):
        for value, name in (
            (self.x, "x"),
            (self.y, "y"),
        ):
            if type(value) is not int or value < 0:
                raise ValueError(
                    f"{name} must be a nonnegative integer"
                )

        positive_integer(self.width, "width")
        positive_integer(self.height, "height")

    @property
    def right(self):
        return self.x + self.width

    @property
    def bottom(self):
        return self.y + self.height

    @property
    def crop_box(self):
        return (
            self.x,
            self.y,
            self.right,
            self.bottom,
        )

    @property
    def area(self):
        return self.width * self.height

    def touches_boundary(self, image_width, image_height):
        return {
            "left": self.x == 0,
            "top": self.y == 0,
            "right": self.right == image_width,
            "bottom": self.bottom == image_height,
        }


@dataclass(frozen=True)
class AxisPlan:
    length: int
    window: int
    stride: int
    count: int

    def positions(self):

        if self.count == 1:
            yield 0
            return

        last = self.length - self.window

        for index in range(self.count - 1):
            yield index * self.stride

        yield last


def plan_axis(length, window, overlap):
    """Plan an axis without allocating its coordinate sequence."""

    positive_integer(length, "Axis length")
    positive_integer(window, "Window length")

    overlap = validate_overlap(overlap)

    window = min(length, window)

    stride = max(
        1,
        window - int(window * overlap),
    )

    distance = length - window

    count = (
        (distance + stride - 1) // stride
    ) + 1

    return AxisPlan(
        length=length,
        window=window,
        stride=stride,
        count=count,
    )


def validate_tile_limit(max_tiles):

    positive_integer(max_tiles, "Maximum tile count")

    if max_tiles > HARD_MAX_TILES:
        raise ValueError(
            f"Maximum tile count cannot exceed {HARD_MAX_TILES}"
        )


def tile_plan(
    image_width,
    image_height,
    *,
    tile_width=640,
    tile_height=640,
    overlap=0.25,
    max_tiles=DEFAULT_MAX_TILES,
):
    """Build a bounded, deterministic sliding-window plan."""

    validate_tile_limit(max_tiles)

    horizontal = plan_axis(
        image_width,
        tile_width,
        overlap,
    )

    vertical = plan_axis(
        image_height,
        tile_height,
        overlap,
    )

    count = horizontal.count * vertical.count

    if count > max_tiles:
        raise ValueError(
            f"Tile plan requires {count} tiles; "
            f"configured limit is {max_tiles}"
        )

    return tuple(
        Tile(
            x=x,
            y=y,
            width=horizontal.window,
            height=vertical.window,
        )
        for y in vertical.positions()
        for x in horizontal.positions()
    )


def map_detection_to_image(
    detection,
    tile,
    image_width,
    image_height,
):
    """Clip a tile-local detection and translate it globally."""

    positive_integer(image_width, "Image width")
    positive_integer(image_height, "Image height")

    if not isinstance(detection, Detection):
        raise TypeError("Expected a Detection instance")

    if not isinstance(tile, Tile):
        raise TypeError("Expected a Tile instance")

    if (
        tile.right > image_width
        or tile.bottom > image_height
    ):
        raise ValueError(
            "Tile extends beyond original image bounds"
        )

    local_box = clip_box(
        detection.box,
        tile.width,
        tile.height,
    )

    if local_box is None:
        return None

    x, y, width, height = local_box

    translated = (
        x + tile.x,
        y + tile.y,
        width,
        height,
    )

    global_box = clip_box(
        translated,
        image_width,
        image_height,
    )

    if global_box is None:
        return None

    return Detection(
        label=detection.label,
        confidence=detection.confidence,
        box=global_box,
    )


def workload_summary(
    image_width,
    image_height,
    tiles,
    *,
    inference_sizes=(416,),
    include_full_image=False,
):
    """Describe planned inference work without running a model."""

    positive_integer(image_width, "Image width")
    positive_integer(image_height, "Image height")

    tiles = tuple(tiles)
    sizes = tuple(inference_sizes)

    if not sizes:
        raise ValueError(
            "At least one inference size is required"
        )

    for size in sizes:
        positive_integer(size, "Inference size")

        if size < 32 or size % 32:
            raise ValueError(
                "Inference sizes must be divisible by 32"
            )

    if len(set(sizes)) != len(sizes):
        raise ValueError("Duplicate inference sizes")

    image_area = image_width * image_height

    tile_pixels = sum(
        tile.area for tile in tiles
    )

    regions = len(tiles) + int(include_full_image)

    source_pixels = (
        tile_pixels
        + (image_area if include_full_image else 0)
    ) * len(sizes)

    network_pixels = regions * sum(
        size * size for size in sizes
    )

    return {
        "image_width": image_width,
        "image_height": image_height,
        "tiles": len(tiles),
        "inference_sizes": list(sizes),
        "full_image_pass": include_full_image,
        "inference_calls": regions * len(sizes),
        "tile_pixels": tile_pixels,
        "source_pixels_processed": source_pixels,
        "network_input_pixels": network_pixels,
        "tile_coverage_ratio": (
            tile_pixels / image_area
        ),
    }
