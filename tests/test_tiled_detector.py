import unittest

from unittest.mock import Mock

from PIL import Image

from visionforge.schema import Detection
from visionforge.tiled_detector import (
    TiledDetector,
    TiledInferenceOptions,
)


class RecordingDetector:

    def __init__(self, predictions=None):

        self.calls = []

        self.predictions = (
            predictions if predictions is not None else []
        )

    def detect(self, image, confidence, nms, size):

        self.calls.append({
            "image_size": image.size,
            "confidence": confidence,
            "nms": nms,
            "size": size,
        })

        return list(self.predictions)


class TiledDetectorTest(unittest.TestCase):

    def setUp(self):

        self.image = Image.new(
            "RGB",
            (800, 800),
            "white",
        )

        self.addCleanup(self.image.close)

    def options(self, **kwargs):

        values = {
            "tile_width": 400,
            "tile_height": 400,
            "overlap": 0,
        }

        values.update(kwargs)

        return TiledInferenceOptions(**values)

    def test_single_scale_inference(self):

        backend = RecordingDetector()

        detector = TiledDetector(
            backend,
            self.options(),
        )

        detector.detect(self.image)

        self.assertEqual(len(backend.calls), 4)

        self.assertTrue(all(
            call["image_size"] == (400, 400)
            for call in backend.calls
        ))

    def test_multiple_inference_scales(self):

        backend = RecordingDetector()

        detector = TiledDetector(
            backend,
            self.options(inference_sizes=(416, 608)),
        )

        detector.detect(self.image)

        self.assertEqual(len(backend.calls), 8)

        self.assertEqual(
            [call["size"] for call in backend.calls],
            [416, 608] * 4,
        )

    def test_full_image_pass(self):

        backend = RecordingDetector()

        detector = TiledDetector(
            backend,
            self.options(include_full_image=True),
        )

        detector.detect(self.image)

        self.assertEqual(len(backend.calls), 5)

        self.assertEqual(
            backend.calls[-1]["image_size"],
            (800, 800),
        )

    def test_duplicate_full_image_pass_avoided(self):

        backend = RecordingDetector()

        detector = TiledDetector(
            backend,
            self.options(
                tile_width=1000,
                tile_height=1000,
                include_full_image=True,
            ),
        )

        detector.detect(self.image)

        self.assertEqual(len(backend.calls), 1)

    def test_global_coordinates(self):

        backend = RecordingDetector([
            Detection("car", 0.9, (10, 20, 30, 40))
        ])

        detector = TiledDetector(
            backend,
            self.options(),
        )

        results = detector.detect(self.image)

        self.assertEqual(
            [item.box for item in results],
            [
                (10, 20, 30, 40),
                (410, 20, 30, 40),
                (10, 420, 30, 40),
                (410, 420, 30, 40),
            ],
        )

    def test_multiscale_duplicate_removal(self):

        backend = RecordingDetector([
            Detection("car", 0.9, (10, 20, 30, 40))
        ])

        detector = TiledDetector(
            backend,
            self.options(inference_sizes=(320, 416, 608)),
        )

        results = detector.detect(self.image)

        self.assertEqual(len(backend.calls), 12)
        self.assertEqual(len(results), 4)

    def test_weighted_fusion_across_tiles(self):

        backend = Mock()

        backend.detect.side_effect = [
            [Detection("car", 0.9, (350, 100, 40, 40))],
            [Detection("car", 0.6, (60, 100, 40, 40))],
        ]

        with Image.new("RGB", (700, 400)) as image:

            detector = TiledDetector(
                backend,
                self.options(
                    overlap=0.25,
                    fusion_method="wbf",
                ),
            )

            results = detector.detect(image)

        self.assertEqual(len(results), 1)

        self.assertEqual(
            results[0].box,
            (354, 100, 40, 40),
        )

    def test_confidence_and_nms_forwarding(self):

        backend = RecordingDetector()

        detector = TiledDetector(
            backend,
            self.options(),
        )

        detector.detect(
            self.image,
            confidence=0.7,
            nms=0.3,
            size=608,
        )

        for call in backend.calls:

            self.assertEqual(call["confidence"], 0.7)
            self.assertEqual(call["nms"], 0.3)
            self.assertEqual(call["size"], 608)

    def test_low_confidence_predictions_filtered(self):

        backend = RecordingDetector([
            Detection("car", 0.2, (10, 20, 30, 40))
        ])

        detector = TiledDetector(
            backend,
            self.options(),
        )

        self.assertEqual(detector.detect(self.image), [])

    def test_call_budget_before_inference(self):

        backend = RecordingDetector()

        detector = TiledDetector(
            backend,
            self.options(max_calls=3),
        )

        with self.assertRaisesRegex(ValueError, "calls"):

            detector.detect(self.image)

        self.assertEqual(backend.calls, [])

    def test_network_pixel_budget_before_inference(self):

        backend = RecordingDetector()

        detector = TiledDetector(
            backend,
            self.options(max_network_pixels=100),
        )

        with self.assertRaisesRegex(ValueError, "pixel budget"):

            detector.detect(self.image)

        self.assertEqual(backend.calls, [])

    def test_candidate_budget(self):

        backend = RecordingDetector([
            Detection("car", 0.9, (10, 20, 30, 40))
        ])

        detector = TiledDetector(
            backend,
            self.options(max_candidates=2),
        )

        with self.assertRaisesRegex(ValueError, "candidate budget"):

            detector.detect(self.image)

        self.assertEqual(len(backend.calls), 3)

    def test_invalid_inference_sizes(self):

        for sizes in (
            (),
            (415,),
            (416, 416),
            (4096,),
        ):

            with self.subTest(sizes=sizes):

                with self.assertRaises(ValueError):

                    self.options(inference_sizes=sizes)

    def test_invalid_backend_rejected(self):

        with self.assertRaises(TypeError):

            TiledDetector(object())

    def test_backend_failure_propagates(self):

        backend = Mock()

        backend.detect.side_effect = RuntimeError(
            "Inference failed"
        )

        detector = TiledDetector(
            backend,
            self.options(),
        )

        with self.assertRaisesRegex(RuntimeError, "Inference failed"):

            detector.detect(self.image)

    def test_empty_predictions(self):

        detector = TiledDetector(
            RecordingDetector(),
            self.options(),
        )

        self.assertEqual(detector.detect(self.image), [])


if __name__ == "__main__":
    unittest.main()
