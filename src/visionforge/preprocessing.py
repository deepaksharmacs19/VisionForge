"""Aspect-ratio-preserving preprocessing and inverse coordinate mapping."""

from dataclasses import dataclass
import math

from PIL import Image


@dataclass(frozen=True)
class LetterboxTransform:
    original_width: int
    original_height: int
    target_width: int
    target_height: int
    resized_width: int
    resized_height: int
    pad_left: int
    pad_top: int

    @property
    def scale_x(self) -> float:
        return self.resized_width / self.original_width

    @property
    def scale_y(self) -> float:
        return self.resized_height / self.original_height

    @property
    def pad_right(self) -> int:
        return self.target_width - self.resized_width - self.pad_left

    @property
    def pad_bottom(self) -> int:
        return self.target_height - self.resized_height - self.pad_top

    @classmethod
    def create(cls, original_size, target_size):
        ow, oh = original_size
        tw, th = target_size

        if any(type(v) is not int or v <= 0
               for v in (ow, oh, tw, th)):
            raise ValueError("Image dimensions must be positive integers")

        scale = min(tw / ow, th / oh)

        rw = max(1, min(tw, round(ow * scale)))
        rh = max(1, min(th, round(oh * scale)))

        return cls(
            original_width=ow,
            original_height=oh,
            target_width=tw,
            target_height=th,
            resized_width=rw,
            resized_height=rh,
            pad_left=(tw - rw) // 2,
            pad_top=(th - rh) // 2,
        )

    def forward_box(self, box):
        x, y, w, h = box

        if not all(math.isfinite(v) for v in box):
            raise ValueError("Box coordinates must be finite")

        if w <= 0 or h <= 0:
            raise ValueError("Box dimensions must be positive")

        return (
            x * self.scale_x + self.pad_left,
            y * self.scale_y + self.pad_top,
            w * self.scale_x,
            h * self.scale_y,
        )

    def inverse_box(self, box):
        x, y, w, h = box

        if not all(math.isfinite(v) for v in box):
            raise ValueError("Box coordinates must be finite")

        if w <= 0 or h <= 0:
            return None

        left = (x - self.pad_left) / self.scale_x
        top = (y - self.pad_top) / self.scale_y

        right = (x + w - self.pad_left) / self.scale_x
        bottom = (y + h - self.pad_top) / self.scale_y

        left = max(0.0, min(self.original_width, left))
        top = max(0.0, min(self.original_height, top))

        right = max(0.0, min(self.original_width, right))
        bottom = max(0.0, min(self.original_height, bottom))

        if right <= left or bottom <= top:
            return None

        return left, top, right - left, bottom - top

    def inverse_normalized_yolo_box(self, box):
        cx, cy, w, h = box

        return self.inverse_box((
            (cx - w / 2) * self.target_width,
            (cy - h / 2) * self.target_height,
            w * self.target_width,
            h * self.target_height,
        ))


def letterbox(image, target_size=(416, 416), fill=(114, 114, 114)):
    transform = LetterboxTransform.create(image.size, target_size)

    resized = image.convert("RGB").resize(
        (transform.resized_width, transform.resized_height),
        Image.Resampling.BILINEAR,
    )

    canvas = Image.new("RGB", target_size, fill)

    canvas.paste(
        resized,
        (transform.pad_left, transform.pad_top),
    )

    return canvas, transform
