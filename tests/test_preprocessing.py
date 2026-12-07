import random
import unittest

from PIL import Image

from visionforge.preprocessing import LetterboxTransform, letterbox


class LetterboxTest(unittest.TestCase):

    def test_landscape_image(self):
        t = LetterboxTransform.create((1920, 1080), (416, 416))

        self.assertEqual(t.resized_width, 416)
        self.assertEqual(t.resized_height, 234)
        self.assertEqual(t.pad_top, 91)
        self.assertEqual(t.pad_bottom, 91)
        self.assertEqual(t.pad_left, 0)

    def test_portrait_image(self):
        t = LetterboxTransform.create((1080, 1920), (416, 416))

        self.assertEqual(t.resized_width, 234)
        self.assertEqual(t.resized_height, 416)
        self.assertEqual(t.pad_left, 91)
        self.assertEqual(t.pad_right, 91)
        self.assertEqual(t.pad_top, 0)

    def test_square_image(self):
        t = LetterboxTransform.create((640, 640), (416, 416))

        self.assertEqual(t.resized_width, 416)
        self.assertEqual(t.resized_height, 416)
        self.assertEqual(t.pad_left, 0)
        self.assertEqual(t.pad_top, 0)

    def test_asymmetric_padding(self):
        t = LetterboxTransform.create((100, 99), (416, 416))

        self.assertEqual(
            t.pad_top + t.resized_height + t.pad_bottom,
            416
        )

        self.assertLessEqual(
            abs(t.pad_top - t.pad_bottom), 1
        )

    def test_non_square_target(self):
        t = LetterboxTransform.create((1000, 500), (640, 480))

        self.assertEqual(t.resized_width, 640)
        self.assertEqual(t.resized_height, 320)
        self.assertEqual(t.pad_top, 80)
        self.assertEqual(t.pad_bottom, 80)

    def test_extremely_wide_image(self):
        t = LetterboxTransform.create((100000, 1), (416, 416))

        self.assertEqual(t.resized_width, 416)
        self.assertEqual(t.resized_height, 1)

    def test_extremely_tall_image(self):
        t = LetterboxTransform.create((1, 100000), (416, 416))

        self.assertEqual(t.resized_width, 1)
        self.assertEqual(t.resized_height, 416)

    def test_invalid_dimensions(self):
        for size in [(0, 100), (-1, 100), (100.5, 200), (True, 100)]:
            with self.subTest(size=size):
                with self.assertRaises(ValueError):
                    LetterboxTransform.create(size, (416, 416))

    def test_invalid_target_dimensions(self):
        with self.assertRaises(ValueError):
            LetterboxTransform.create((100, 100), (0, 416))

    def test_coordinate_round_trip(self):
        t = LetterboxTransform.create((1920, 1080), (416, 416))
        original = (400, 200, 300, 150)

        recovered = t.inverse_box(t.forward_box(original))

        for expected, actual in zip(original, recovered):
            self.assertAlmostEqual(expected, actual, places=6)

    def test_randomized_coordinate_round_trips(self):
        rng = random.Random(42)

        for _ in range(1000):
            width = rng.randint(1, 8000)
            height = rng.randint(1, 8000)

            t = LetterboxTransform.create(
                (width, height), (416, 416)
            )

            x = rng.uniform(0, width / 2)
            y = rng.uniform(0, height / 2)

            w = rng.uniform(.01, width - x)
            h = rng.uniform(.01, height - y)

            original = (x, y, w, h)

            recovered = t.inverse_box(t.forward_box(original))

            self.assertIsNotNone(recovered)

            for expected, actual in zip(original, recovered):
                self.assertAlmostEqual(expected, actual, places=6)

    def test_box_entirely_inside_padding(self):
        t = LetterboxTransform.create((1920, 1080), (416, 416))

        self.assertIsNone(t.inverse_box((10, 10, 30, 30)))

    def test_partial_padding_overlap(self):
        t = LetterboxTransform.create((100, 50), (100, 100))

        result = t.inverse_box((10, 15, 20, 20))

        self.assertEqual(result, (10, 0, 20, 10))

    def test_clipping_to_original_bounds(self):
        t = LetterboxTransform.create((100, 50), (100, 100))

        result = t.inverse_box((-10, 15, 150, 100))

        self.assertEqual(result, (0, 0, 100, 50))

    def test_degenerate_boxes(self):
        t = LetterboxTransform.create((100, 100), (416, 416))

        self.assertIsNone(t.inverse_box((0, 0, 0, 20)))
        self.assertIsNone(t.inverse_box((0, 0, 20, -1)))

    def test_nonfinite_coordinates(self):
        t = LetterboxTransform.create((100, 100), (416, 416))

        for value in [float("nan"), float("inf"), -float("inf")]:
            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    t.inverse_box((value, 0, 20, 20))

    def test_normalized_yolo_coordinates(self):
        t = LetterboxTransform.create((100, 50), (100, 100))

        result = t.inverse_normalized_yolo_box(
            (.5, .5, .2, .2)
        )

        for expected, actual in zip((40, 15, 20, 20), result):
            self.assertAlmostEqual(expected, actual)

    def test_output_pixels_and_padding(self):
        image = Image.new("RGB", (100, 50), (255, 0, 0))

        output, t = letterbox(image, (100, 100))

        self.assertEqual(output.size, (100, 100))
        self.assertEqual(output.getpixel((0, 0)), (114, 114, 114))
        self.assertEqual(output.getpixel((50, 50)), (255, 0, 0))

    def test_grayscale_conversion(self):
        image = Image.new("L", (100, 50), 128)

        output, _ = letterbox(image, (100, 100))

        self.assertEqual(output.mode, "RGB")
        self.assertEqual(output.getpixel((50, 50)), (128, 128, 128))

    def test_original_image_is_not_modified(self):
        image = Image.new("RGB", (100, 50), "red")
        before = image.tobytes()

        letterbox(image)

        self.assertEqual(image.size, (100, 50))
        self.assertEqual(image.tobytes(), before)


if __name__ == "__main__":
    unittest.main()
