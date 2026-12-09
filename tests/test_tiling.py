import math
import random
import unittest

from visionforge.schema import Detection
from visionforge.tiling import (
    Tile,
    plan_axis,
    tile_plan,
    map_detection_to_image,
    workload_summary,
)


class TilingTest(unittest.TestCase):

    def test_small_image_single_tile(self):

        tiles = tile_plan(320, 240)

        self.assertEqual(
            tiles,
            (Tile(0, 0, 320, 240),),
        )

    def test_exact_tile_dimensions(self):

        tiles = tile_plan(
            640, 640,
            tile_width=640,
            tile_height=640,
        )

        self.assertEqual(
            tiles,
            (Tile(0, 0, 640, 640),),
        )

    def test_overlapping_axis_positions(self):

        plan = plan_axis(1000, 416, 0.25)

        self.assertEqual(plan.stride, 312)

        self.assertEqual(
            list(plan.positions()),
            [0, 312, 584],
        )

    def test_boundary_aligned_final_tile(self):

        plan = plan_axis(1000, 400, 0)

        self.assertEqual(
            list(plan.positions()),
            [0, 400, 600],
        )

    def test_rectangular_tile_plan(self):

        tiles = tile_plan(
            1000, 700,
            tile_width=416,
            tile_height=416,
            overlap=0.25,
        )

        self.assertEqual(len(tiles), 6)

        self.assertEqual(
            tiles[-1],
            Tile(584, 284, 416, 416),
        )

    def test_row_major_ordering(self):

        tiles = tile_plan(
            800, 800,
            tile_width=400,
            tile_height=400,
            overlap=0,
        )

        self.assertEqual(
            tiles,
            (
                Tile(0, 0, 400, 400),
                Tile(400, 0, 400, 400),
                Tile(0, 400, 400, 400),
                Tile(400, 400, 400, 400),
            ),
        )

    def test_no_duplicate_tiles(self):

        tiles = tile_plan(
            1200, 900,
            tile_width=400,
            tile_height=300,
            overlap=0.3,
        )

        self.assertEqual(
            len(tiles),
            len(set(tiles)),
        )

    def test_randomized_complete_pixel_coverage(self):

        generator = random.Random(42)

        for _ in range(100):

            width = generator.randint(5, 40)
            height = generator.randint(5, 40)

            tile_width = generator.randint(5, 20)
            tile_height = generator.randint(5, 20)

            overlap = generator.choice(
                (0, 0.1, 0.25, 0.5)
            )

            tiles = tile_plan(
                width,
                height,
                tile_width=tile_width,
                tile_height=tile_height,
                overlap=overlap,
                max_tiles=512,
            )

            covered = set()

            for tile in tiles:

                self.assertGreaterEqual(tile.x, 0)
                self.assertGreaterEqual(tile.y, 0)

                self.assertLessEqual(tile.right, width)
                self.assertLessEqual(tile.bottom, height)

                covered.update(
                    (x, y)
                    for y in range(tile.y, tile.bottom)
                    for x in range(tile.x, tile.right)
                )

            expected = {
                (x, y)
                for y in range(height)
                for x in range(width)
            }

            self.assertEqual(covered, expected)

    def test_invalid_image_dimensions(self):

        for width in (0, -1, True, 1.5):

            with self.subTest(width=width):

                with self.assertRaises(ValueError):
                    tile_plan(width, 100)

    def test_invalid_overlap(self):

        for overlap in (
            -0.1, 1, 1.1,
            math.nan, math.inf,
            True, "0.25",
        ):

            with self.subTest(overlap=overlap):

                with self.assertRaises(ValueError):
                    tile_plan(
                        100, 100,
                        overlap=overlap,
                    )

    def test_tile_limit_enforced(self):

        with self.assertRaisesRegex(
            ValueError, "configured limit"
        ):

            tile_plan(
                1000000,
                1000000,
                tile_width=32,
                tile_height=32,
                overlap=0.9,
                max_tiles=100,
            )

    def test_hard_tile_limit(self):

        with self.assertRaises(ValueError):

            tile_plan(
                100, 100,
                max_tiles=4097,
            )

    def test_detection_coordinate_translation(self):

        detection = Detection(
            "person",
            0.95,
            (10, 20, 30, 40),
        )

        result = map_detection_to_image(
            detection,
            Tile(200, 300, 400, 400),
            1000,
            1000,
        )

        self.assertEqual(
            result.box,
            (210, 320, 30, 40),
        )

        self.assertEqual(result.label, "person")
        self.assertEqual(result.confidence, 0.95)

    def test_detection_clipped_at_tile_boundary(self):

        detection = Detection(
            "car",
            0.9,
            (80, 70, 50, 60),
        )

        result = map_detection_to_image(
            detection,
            Tile(100, 200, 100, 100),
            500,
            500,
        )

        self.assertEqual(
            result.box,
            (180, 270, 20, 30),
        )

    def test_negative_local_coordinates_clipped(self):

        detection = Detection(
            "person",
            0.9,
            (-10, -20, 30, 40),
        )

        result = map_detection_to_image(
            detection,
            Tile(100, 200, 100, 100),
            500,
            500,
        )

        self.assertEqual(
            result.box,
            (100, 200, 20, 20),
        )

    def test_detection_outside_tile_discarded(self):

        detection = Detection(
            "person",
            0.9,
            (200, 200, 10, 10),
        )

        result = map_detection_to_image(
            detection,
            Tile(0, 0, 100, 100),
            500,
            500,
        )

        self.assertIsNone(result)

    def test_invalid_tile_bounds_rejected(self):

        with self.assertRaises(ValueError):

            map_detection_to_image(
                Detection(
                    "car", 0.9,
                    (0, 0, 20, 20),
                ),
                Tile(450, 450, 100, 100),
                500,
                500,
            )

    def test_tile_boundary_flags(self):

        tile = Tile(0, 200, 100, 100)

        self.assertEqual(
            tile.touches_boundary(300, 300),
            {
                "left": True,
                "top": False,
                "right": False,
                "bottom": True,
            },
        )

    def test_multiscale_workload_summary(self):

        tiles = tile_plan(
            800, 800,
            tile_width=400,
            tile_height=400,
            overlap=0,
        )

        summary = workload_summary(
            800, 800,
            tiles,
            inference_sizes=(416, 608),
            include_full_image=True,
        )

        self.assertEqual(summary["tiles"], 4)
        self.assertEqual(summary["inference_calls"], 10)

        self.assertEqual(
            summary["network_input_pixels"],
            5 * (416 ** 2 + 608 ** 2),
        )

    def test_invalid_inference_sizes(self):

        tiles = tile_plan(100, 100)

        for sizes in (
            (),
            (415,),
            (0,),
            (416, 416),
        ):

            with self.subTest(sizes=sizes):

                with self.assertRaises(ValueError):

                    workload_summary(
                        100,
                        100,
                        tiles,
                        inference_sizes=sizes,
                    )


if __name__ == "__main__":
    unittest.main()
