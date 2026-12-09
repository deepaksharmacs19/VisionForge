"""Boundary reconstruction and resource protection regression tests."""

import unittest

from unittest.mock import Mock

from PIL import Image

from visionforge.schema import Detection
from visionforge.fusion import fuse_detections
from visionforge.tiled_detector import (
    TiledDetector,
    TiledInferenceOptions,
)
from visionforge.cli import parser, tiled_options


class TiledSafetyTest(unittest.TestCase):

    def test_region_budget_rejects_before_inference(self):

        backend = Mock()
        backend.detect.return_value = []

        detector = TiledDetector(
            backend,
            TiledInferenceOptions(
                tile_width=400,
                tile_height=400,
                max_region_pixels=10000,
            ),
        )

        with Image.new("RGB", (800, 800)) as image:

            with self.assertRaisesRegex(
                ValueError, "Source region"
            ):
                detector.detect(image)

        backend.detect.assert_not_called()

    def test_full_image_pass_region_budget(self):

        backend = Mock()

        detector = TiledDetector(
            backend,
            TiledInferenceOptions(
                tile_width=400,
                tile_height=400,
                include_full_image=True,
                max_region_pixels=200000,
            ),
        )

        with self.assertRaisesRegex(
            ValueError, "Source region"
        ):
            detector.plan(800, 800)

        backend.detect.assert_not_called()

    def test_region_budget_exact_boundary(self):

        detector = TiledDetector(
            Mock(),
            TiledInferenceOptions(
                tile_width=400,
                tile_height=400,
                max_region_pixels=160000,
            ),
        )

        _, report = detector.plan(800, 800)

        self.assertEqual(
            report["largest_region_pixels"],
            160000,
        )

    def test_invalid_region_limits(self):

        for limit in (
            0, -1, True, 1.5, 128000001
        ):

            with self.subTest(limit=limit):

                with self.assertRaises(ValueError):

                    TiledInferenceOptions(
                        max_region_pixels=limit
                    )

    def test_cli_region_budget(self):

        args = parser().parse_args([
            "annotate",
            "sample.png",
            "--output", "annotated.png",
            "--tiled",
            "--max-region-pixels", "1000000",
        ])

        options = tiled_options(args)

        self.assertEqual(
            options.max_region_pixels,
            1000000,
        )

    def test_overlapping_tiles_reconstruct_same_object(self):

        backend = Mock()

        backend.detect.side_effect = [
            [Detection("car", 0.95, (350, 100, 40, 40))],
            [Detection("car", 0.90, (50, 100, 40, 40))],
        ]

        detector = TiledDetector(
            backend,
            TiledInferenceOptions(
                tile_width=400,
                tile_height=400,
                overlap=0.25,
            ),
        )

        with Image.new("RGB", (700, 400)) as image:
            results = detector.detect(image)

        self.assertEqual(len(results), 1)
        self.assertEqual(
            results[0].box,
            (350, 100, 40, 40),
        )

    def test_full_image_and_tile_duplicates_removed(self):

        backend = Mock()

        backend.detect.side_effect = [
            [Detection("car", 0.9, (100, 100, 30, 30))],
            [],
            [Detection("car", 0.95, (100, 100, 30, 30))],
        ]

        detector = TiledDetector(
            backend,
            TiledInferenceOptions(
                tile_width=400,
                tile_height=400,
                overlap=0,
                include_full_image=True,
            ),
        )

        with Image.new("RGB", (800, 400)) as image:
            results = detector.detect(image)

        self.assertEqual(len(results), 1)
        self.assertEqual(results[0].confidence, 0.95)

    def test_boundary_clipping_preserves_global_bounds(self):

        backend = Mock()

        backend.detect.return_value = [
            Detection("car", 0.9, (380, 380, 50, 50)),
        ]

        detector = TiledDetector(
            backend,
            TiledInferenceOptions(
                tile_width=400,
                tile_height=400,
                overlap=0,
            ),
        )

        with Image.new("RGB", (800, 800)) as image:
            results = detector.detect(image)

        self.assertEqual(len(results), 4)

        for result in results:

            x, y, width, height = result.box

            self.assertGreaterEqual(x, 0)
            self.assertGreaterEqual(y, 0)
            self.assertLessEqual(x + width, 800)
            self.assertLessEqual(y + height, 800)
            self.assertEqual(width, 20)
            self.assertEqual(height, 20)

    def test_invalid_backend_coordinates_rejected(self):

        backend = Mock()

        backend.detect.return_value = [
            Detection("car", 0.9, (10.5, 20, 30, 40)),
        ]

        detector = TiledDetector(backend)

        with Image.new("RGB", (100, 100)) as image:

            with self.assertRaisesRegex(
                ValueError, "coordinates"
            ):
                detector.detect(image)

    def test_fusion_does_not_remove_different_classes(self):

        predictions = [
            Detection("car", 0.9, (0, 0, 50, 50)),
            Detection("person", 0.8, (0, 0, 50, 50)),
        ]

        for method in ("nms", "wbf"):

            with self.subTest(method=method):

                results = fuse_detections(
                    predictions,
                    method=method,
                )

                self.assertEqual(
                    {item.label for item in results},
                    {"car", "person"},
                )


if __name__ == "__main__":
    unittest.main()
